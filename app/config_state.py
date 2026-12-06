"""Config state accessors - thin indirection over the global config dict.

Provides get/replace/init operations so mutations route through
_persist_config_snapshot instead of bare dict assignment.

Secrets are stored ENCRYPTED in _config (using Fernet + DPAPI).
get_config() returns DECRYPTED values transparently.
replace_config() ENCRYPTS values before storing.
"""
from __future__ import annotations

import os
import shutil
import threading

import yaml

_YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
_YAML_DUMPER = getattr(yaml, "CSafeDumper", yaml.SafeDumper)

_CONFIG_STATE_LOCK = threading.RLock()
_CONFIG_WRITE_LOCK = threading.RLock()

_config: dict = {}
_decrypted_cache: dict | None = None
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def get_config() -> dict:
    """Return the live config dict with secrets DECRYPTED.

    All existing code that reads api_key/password gets plaintext.
    The internal _config stores encrypted values.

    PERFORMANCE: The decrypted result is cached in _decrypted_cache.
    Invalidation/refresh happens atomically under _CONFIG_STATE_LOCK in
    replace_config() and init_config(). With 50+ providers and 100+
    connections, re-decrypting on every request (50+ call sites in main.py)
    adds significant latency.
    """
    global _decrypted_cache
    cached = _decrypted_cache
    if cached is not None:
        return cached
    with _CONFIG_STATE_LOCK:
        if _decrypted_cache is not None:
            return _decrypted_cache
        from app.crypto import decrypt_config_secrets
        _decrypted_cache = decrypt_config_secrets(_config)
        return _decrypted_cache


def replace_config(new_config: dict) -> None:
    """Replace the entire config dict. Secrets are ENCRYPTED before storage.

    Pre-builds the decrypted snapshot off-lock before swapping both pointers
    atomically under _CONFIG_STATE_LOCK so concurrent event-loop readers
    never observe a stale cache race or pay decrypt cost on the hot path.
    """
    global _config, _decrypted_cache
    from app.crypto import (
        clone_config_for_encryption,
        decrypt_config_secrets,
        encrypt_config_secrets,
    )
    encrypted = encrypt_config_secrets(clone_config_for_encryption(new_config))
    decrypted = decrypt_config_secrets(encrypted)
    with _CONFIG_STATE_LOCK:
        _config = encrypted
        _decrypted_cache = decrypted


def patch_provider_cached(provider_id: str, decrypted_provider: dict) -> None:
    """Incrementally update a single provider in both encrypted & decrypted snapshots.

    Avoids re-encrypting/re-decrypting all 90+ sibling providers and 5,000+ models
    on granular ``PATCH /api/providers/*`` writes (< 0.2 ms).
    """
    global _config, _decrypted_cache
    import copy
    from app.crypto import clone_config_for_encryption, encrypt_config_secrets

    dec_prov_copy = copy.deepcopy(decrypted_provider)
    single_dec = {"providers": {provider_id: dec_prov_copy}}
    single_enc = encrypt_config_secrets(clone_config_for_encryption(single_dec))["providers"][provider_id]

    with _CONFIG_STATE_LOCK:
        new_enc = dict(_config) if isinstance(_config, dict) else {}
        enc_provs = dict(new_enc.get("providers") or {})
        enc_provs[provider_id] = single_enc
        new_enc["providers"] = enc_provs

        base_dec = _decrypted_cache if isinstance(_decrypted_cache, dict) else None
        if base_dec is None:
            from app.crypto import decrypt_config_secrets
            new_dec = decrypt_config_secrets(new_enc)
        else:
            new_dec = dict(base_dec)
            dec_provs = dict(new_dec.get("providers") or {})
            dec_provs[provider_id] = dec_prov_copy
            new_dec["providers"] = dec_provs

        _config = new_enc
        _decrypted_cache = new_dec


def remove_provider_cached(provider_id: str) -> None:
    """Incrementally remove a single provider from both in-memory snapshots."""
    global _config, _decrypted_cache
    with _CONFIG_STATE_LOCK:
        new_enc = dict(_config) if isinstance(_config, dict) else {}
        enc_provs = dict(new_enc.get("providers") or {})
        enc_provs.pop(provider_id, None)
        new_enc["providers"] = enc_provs

        if isinstance(_decrypted_cache, dict):
            new_dec = dict(_decrypted_cache)
            dec_provs = dict(new_dec.get("providers") or {})
            dec_provs.pop(provider_id, None)
            new_dec["providers"] = dec_provs
        else:
            new_dec = None

        _config = new_enc
        _decrypted_cache = new_dec


def patch_section_cached(section: str, decrypted_value) -> None:
    """Incrementally update a single top-level config section in both snapshots."""
    global _config, _decrypted_cache
    import copy
    from app.crypto import encrypt_value, is_encrypted

    dec_copy = copy.deepcopy(decrypted_value)
    if section == "admin" and isinstance(dec_copy, dict):
        enc_val = copy.deepcopy(dec_copy)
        pw = enc_val.get("password")
        if pw and isinstance(pw, str) and not is_encrypted(pw):
            enc_val["password"] = encrypt_value(pw)
    elif section == "providers" and isinstance(dec_copy, dict):
        from app.crypto import encrypt_config_secrets

        enc_val = encrypt_config_secrets({"providers": copy.deepcopy(dec_copy)})["providers"]
    else:
        enc_val = copy.deepcopy(dec_copy)

    with _CONFIG_STATE_LOCK:
        new_enc = dict(_config) if isinstance(_config, dict) else {}
        new_enc[section] = enc_val

        if isinstance(_decrypted_cache, dict):
            new_dec = dict(_decrypted_cache)
            new_dec[section] = dec_copy
        else:
            new_dec = None

        _config = new_enc
        _decrypted_cache = new_dec


def get_mutable_config() -> dict:
    """Return a fresh, fully-decrypted DEEP copy of the live config.

    get_config() returns a shallow copy whose `providers`/`admin` are deep-copied
    but whose other top-level sections are shared references. That is correct for
    READS, but a mutation to `providers` on it silently hits a throwaway clone and
    never reaches the live master (the self-heal enable/disable no-op).

    Use this when you intend to MUTATE the config: mutate the returned dict, then
    commit it via main._replace_runtime_config(mutated) — the single sanctioned
    runtime swap path (persist -> replace_config -> reconfigure breaker). This
    never hands out the raw master, preserving the encrypt-on-read contract.
    """
    import copy
    return copy.deepcopy(get_config())


def init_config(path: str | None = None) -> None:
    """Load config from YAML, set defaults, migrate plaintext secrets.

    Raises a FileNotFoundError with first-run setup guidance when the config is
    absent. config.yaml is intentionally gitignored (it holds live credentials),
    so a fresh clone has no config until the user copies the example template.

    Path resolution (Bug 3, 2026-09-29): ``None`` resolves to the repo-root
    ``config.yaml``, overridable with the ``BSL_CONFIG_PATH`` env var. The old
    bare-relative default resolved against the process CWD, so a test run or
    script launched from anywhere but the repo root read (and, via the
    plaintext-migration write below, MUTATED) whatever ``config.yaml`` happened
    to sit in that directory.
    """
    use_default_path = path is None
    if use_default_path:
        path = os.environ.get(
            "BSL_CONFIG_PATH",
            os.path.join(_PROJECT_ROOT, "config.yaml"),
        )

    with _CONFIG_WRITE_LOCK:
        _init_config_locked(path, use_default_path)


def _init_config_locked(path: str, use_default_path: bool) -> None:
    global _config, _decrypted_cache
    from app.storage.sqlite_store import get_state_store, is_sqlite_enabled, resolve_state_db_path

    store = None
    loaded_from_sqlite = False
    if is_sqlite_enabled():
        db_path = resolve_state_db_path(path)
        if os.path.exists(path) or os.path.exists(db_path):
            try:
                store = get_state_store(path)
            except Exception as _st_err:
                print(f"[SQLiteStore] Open failed (falling back to YAML): {_st_err}", flush=True)
                store = None

    if store is not None and not store.should_import_yaml(path):
        raw = store.load_full_config(decrypt=False)
        loaded_from_sqlite = True
    else:
        if not os.path.exists(path):
            example_path = os.path.join(_PROJECT_ROOT, "config.example.yaml")
            if use_default_path and os.path.exists(example_path):
                os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
                shutil.copyfile(example_path, path)
                if store is None and is_sqlite_enabled():
                    try:
                        store = get_state_store(path)
                    except Exception as _st_err:
                        print(f"[SQLiteStore] Open failed (falling back to YAML): {_st_err}", flush=True)
                        store = None
            else:
                example = "config.example.yaml"
                hint = (
                    f"Configuration file not found: {path}\n\n"
                    "BSL Router needs a config.yaml to start. It is not included in the\n"
                    "repository because it holds live API credentials.\n\n"
                    "To create one:\n"
                    f"    copy {example} {path}        (Windows)\n"
                    f"    cp {example} {path}          (macOS/Linux)\n\n"
                    f"Then edit {path} and add your provider credentials.\n"
                    "See docs/ARCHITECTURE.md for the full configuration reference."
                )
                if not os.path.exists(example_path):
                    hint += (
                        f"\n\nWARNING: {example} is also missing. Your checkout may be "
                        "incomplete - try re-cloning the repository."
                    )
                raise FileNotFoundError(hint)

        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.load(f, Loader=_YAML_LOADER)

        # An empty or comment-only YAML file parses to None, which would crash every
        # downstream .get() call with a confusing AttributeError.
        if raw is None:
            raise ValueError(
                f"Configuration file is empty: {path}\n\n"
                "Copy config.example.yaml over it to get a working starting point."
            )
        if not isinstance(raw, dict):
            raise ValueError(
                f"Configuration file must contain a YAML mapping at the top level: {path}\n"
                f"Found {type(raw).__name__} instead."
            )

    # Ensure admin config defaults exist
    if "admin" not in raw:
        raw["admin"] = {}
    raw["admin"].setdefault("password_enabled", False)
    raw["admin"].setdefault("password", "123456")

    # Update config defaults
    raw.setdefault("update", {})
    raw["update"].setdefault("github_repo", "")
    raw["update"].setdefault("check_enabled", True)
    raw["update"].setdefault("auto_check_interval", 300)

    # Antigravity integration defaults
    integration = raw.get("antigravity_integration")
    if not isinstance(integration, dict):
        integration = {}
        raw["antigravity_integration"] = integration
    integration.setdefault("enabled", False)
    integration.setdefault("mappings", {})

    # Enforce canonical type + format for known OAuth providers present in config
    _oauth_formats = {
        "claude": "anthropic",
        "kiro": "kiro",
        "codex": "openai",
        "antigravity": "openai",
        "github": "openai",
        "grok-cli": "openai",
        "cursor": "openai",
    }
    _raw_provs = raw.get("providers")
    if isinstance(_raw_provs, dict):
        for _pid, _pfmt in _oauth_formats.items():
            _pcfg = _raw_provs.get(_pid)
            if isinstance(_pcfg, dict):
                _pcfg["type"] = "oauth"
                _pcfg["format"] = _pfmt

    # One-time migration: detect plaintext secrets and encrypt them
    from app.crypto import migrate_plaintext_config
    raw, migrated = migrate_plaintext_config(raw)
    if migrated and not loaded_from_sqlite:
        shutil.copy2(path, path + ".pre-encryption.bak")
        with open(path, "w", encoding="utf-8") as f:
            yaml.dump(raw, f, Dumper=_YAML_DUMPER, default_flow_style=False, sort_keys=False)
        print("[CRYPTO] Migrated plaintext secrets to encrypted format. "
              "Backup saved as config.yaml.pre-encryption.bak", flush=True)

    # Store encrypted internally
    from app.crypto import decrypt_config_secrets, encrypt_config_secrets
    encrypted = encrypt_config_secrets(raw)
    if store is not None and not loaded_from_sqlite:
        try:
            store.save_full_config(encrypted, already_encrypted=True, yaml_sync_path=path)
        except Exception as _imp_err:
            print(f"[SQLiteStore] Initial YAML import failed (continuing with YAML): {_imp_err}", flush=True)
    decrypted = decrypt_config_secrets(encrypted)
    with _CONFIG_STATE_LOCK:
        _config = encrypted
        _decrypted_cache = decrypted
