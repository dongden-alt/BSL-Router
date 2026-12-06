"""Antigravity & Claude Code integration config validation and atomic settings sync (Phase 3 Step 3.2).

Extracted from ``app/main.py`` with full monkeypatch compatibility via late
attribute resolution against ``app.main``.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from pathlib import Path

from app.config_state import get_config as cs_get_config
from app.ls_components import (
    validate_ls_components_config as _validate_ls_components_config,
)

_REPO_ROOT_FALLBACK = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_BLACKSAND_MODEL_ALIASES_FALLBACK = {
    "blacksand-chat": "blacksand-chat",
    "bsl-chat": "blacksand-chat",
    "BSL-Chat": "blacksand-chat",
    "blacksand-lite": "blacksand-lite",
    "bsl-lite": "blacksand-lite",
    "BSL-Lite": "blacksand-lite",
    "blacksand-agentic": "blacksand-agentic",
    "bsl-agentic": "blacksand-agentic",
    "BSL-Agentic": "blacksand-agentic",
    "blacksand-agentic-ultra": "blacksand-agentic-ultra",
    "bsl-agentic-ultra": "blacksand-agentic-ultra",
    "BSL-Agentic-Ultra": "blacksand-agentic-ultra",
    "blacksand-agentic-max": "blacksand-agentic-max",
    "bsl-agentic-max": "blacksand-agentic-max",
    "BSL-Agentic-Max": "blacksand-agentic-max",
}

ANTIGRAVITY_INTEGRATION_SLOTS = (
    "gemini-3.8-flash-tiered",
    "gemini-4-argon-low",
    "gemini-4-argon-medium",
    "gemini-4-argon-high",
    "gemini-4-carbon-low",
    "gemini-4-carbon-medium",
    "gemini-4-carbon-high",
    "gemini-4-neon-low",
    "gemini-4-neon-medium",
    "gemini-4-neon-high",
    "gemini-4-neon-xhigh",
    "gemini-2.5-pro",
)
_ANTIGRAVITY_INTEGRATION_SLOT_SET = frozenset(ANTIGRAVITY_INTEGRATION_SLOTS)

_ANTIGRAVITY_LEGACY_SLOT_MIGRATIONS = {
    "gemini-3-flash-agent": "gemini-3.8-flash-tiered",
    "gemini-pro-agent": "gemini-3.8-flash-tiered",
    "gemini-3-flash": "gemini-3.8-flash-tiered",
}

_ANTIGRAVITY_OBSOLETE_SLOTS = frozenset({
    "gemini-3.6-flash-high",
    "gemini-3.6-flash-medium",
    "gemini-3.6-flash-low",
    "gemini-4-argon",
    "gemini-3.1-pro-low",
    "gemini-3.1-pro-high",
    "claude-opus-5-5-low",
    "claude-opus-5-5-medium",
    "claude-opus-5-5-high",
    "claude-sonnet-5-5-low",
    "claude-sonnet-5-5-medium",
    "claude-sonnet-5-5-high",
    "claude-sonnet-4-6",
    "claude-opus-4-6-thinking",
    "gemini-default",
    "gemini-3.5-flash-extra-low",
    "gemini-3.1-pro-request-antigravity",
    "gemini-3-flash",
    "gemini-3.5-flash-medium",
    "gemini-3.5-flash-high",
    "gemini-3.5-flash-low",
    "gpt-oss-120b-medium",
})

_ANTIGRAVITY_NATIVE_BASE_URL = "https://daily-cloudcode-pa.googleapis.com"
_ANTIGRAVITY_NATIVE_HOSTS = frozenset({
    "daily-cloudcode-pa.googleapis.com",
    "cloudcode-pa.googleapis.com",
})
_ANTIGRAVITY_INTEGRATION_LOCK = asyncio.Lock()

_QUOTA_SAVER_PERSISTENT_PATH = Path.home() / ".gemini" / "blacksand-studio" / "quota-saver-config.json"
_STUDIO_RUNTIME_STATE_PATH = Path(
    os.environ.get("BSL_STUDIO_RUNTIME_STATE_PATH")
    or (Path(_REPO_ROOT_FALLBACK).parent / "Studio Setup" / "packages" / "skills-hub" / "hooks" / "bsl-runtime-state.json")
)

_DEFAULT_ANTIGRAVITY_QUOTA_SAVER = {
    "enabled": True,
    "native_hydrogen_offload": True,
    "mode": "native_first",
    "fast_native_model": "gemini-4-hydrogen-low",
    "routine_native_model": "gemini-4-hydrogen-medium",
    "offload_subagents": True,
    "offload_tool_followups": False,
    "strict_hydrogen_parity": True,
    "fallback_models": [
        {"target": "Deepseek-V4-Flash", "display_name": "Deepseek-V4-Flash (BSL Forge Free)", "enabled": True},
        {"target": "GLM", "display_name": "GLM (Zhipu Agentic)", "enabled": True},
        {"target": "Qwen-Max", "display_name": "Qwen-Max (Coding & Tooling)", "enabled": True},
        {"target": "Kimi", "display_name": "Kimi K2.5 (Long Context)", "enabled": True},
    ],
}

_CLAUDE_SETTINGS_PATH = None
_AG_RESERVED_INDICES = {
    16, 18, 19, 20, 21, 26, 28, 35, 36, 37, 50, 71, 72, 73, 84, 187, 198,
    318, 319, 320, 322, 417, 418, 419, 427, 437, 438,
    525, 526, 527, 528, 531, 532, 533, 534, 535,
}


def _main_mod():
    return sys.modules.get("app.main")


def _hook(name: str, fallback):
    m = _main_mod()
    if m is not None and hasattr(m, name):
        return getattr(m, name)
    return fallback


def _antigravity_integration_settings(config_data=None) -> dict:
    config = _hook("cs_get_config", cs_get_config)()
    source = config if config_data is None else config_data
    integration = source.get("antigravity_integration", {}) if isinstance(source, dict) else {}
    if not isinstance(integration, dict):
        integration = {}
    mappings = integration.get("mappings", {})
    return {
        "enabled": bool(integration.get("enabled", False)),
        "mappings": mappings if isinstance(mappings, dict) else {},
    }


def _is_known_antigravity_mapping_target(config_data: dict, target: str) -> bool:
    combo_ids = {
        combo.get("alias")
        for combo in config_data.get("combos", [])
        if isinstance(combo, dict) and isinstance(combo.get("alias"), str)
    }
    if target in combo_ids:
        return True

    aliases_map = _hook("_BLACKSAND_MODEL_ALIASES", _BLACKSAND_MODEL_ALIASES_FALLBACK)
    norm_fn = _hook("_normalize_blacksand_model_id", lambda m: aliases_map.get(m, m))
    if isinstance(target, str) and norm_fn(target) in aliases_map.values():
        return True

    provider_id, separator, model_id = target.partition("/")
    if not separator or not provider_id or not model_id:
        return False
    provider = config_data.get("providers", {}).get(provider_id)
    return bool(
        isinstance(provider, dict)
        and any(
            isinstance(model, dict) and model.get("id") == model_id
            for model in provider.get("models", [])
        )
    )


def _migrate_antigravity_integration_mappings(mappings: dict) -> dict:
    """Migrate the one proven legacy alias and discard uncertain retired slots."""
    current_mappings = {
        source_model: target
        for source_model, target in mappings.items()
        if source_model in _ANTIGRAVITY_INTEGRATION_SLOT_SET
    }
    migrated_mappings = dict(current_mappings)

    for source_model, destination_model in _ANTIGRAVITY_LEGACY_SLOT_MIGRATIONS.items():
        if source_model not in mappings:
            continue
        if destination_model in current_mappings:
            print(
                f"[AntigravityIntegration] retained current {destination_model!r} mapping "
                f"over legacy {source_model!r}.",
                flush=True,
            )
            continue
        migrated_mappings[destination_model] = mappings[source_model]
        print(
            f"[AntigravityIntegration] migrated legacy {source_model!r} mapping "
            f"to {destination_model!r}.",
            flush=True,
        )

    dropped_slots = [
        source_model
        for source_model in mappings
        if source_model in _ANTIGRAVITY_OBSOLETE_SLOTS
    ]
    if dropped_slots:
        print(
            "[AntigravityIntegration] dropped obsolete mapping slots: "
            + ", ".join(repr(source_model) for source_model in dropped_slots),
            flush=True,
        )

    for source_model, target in mappings.items():
        if (
            source_model not in _ANTIGRAVITY_INTEGRATION_SLOT_SET
            and source_model not in _ANTIGRAVITY_LEGACY_SLOT_MIGRATIONS
            and source_model not in _ANTIGRAVITY_OBSOLETE_SLOTS
        ):
            migrated_mappings[source_model] = target
    return migrated_mappings


def _validate_antigravity_integration_config(config_data: dict) -> dict:
    """Validate and migrate the direct-integration configuration in place."""
    if not isinstance(config_data, dict):
        raise ValueError("Configuration must be an object.")

    integration = config_data.get("antigravity_integration", {})
    if integration is None:
        integration = {}
    if not isinstance(integration, dict):
        raise ValueError("antigravity_integration must be an object.")

    enabled = integration.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError("antigravity_integration.enabled must be a boolean.")

    mappings = integration.get("mappings", {})
    if mappings is None:
        mappings = {}
    if not isinstance(mappings, dict):
        raise ValueError("antigravity_integration.mappings must be an object.")

    is_known_fn = _hook("_is_known_antigravity_mapping_target", _is_known_antigravity_mapping_target)
    migrate_fn = _hook("_migrate_antigravity_integration_mappings", _migrate_antigravity_integration_mappings)

    normalized_mappings = {}
    for source_model, target in migrate_fn(mappings).items():
        if source_model not in _ANTIGRAVITY_INTEGRATION_SLOT_SET:
            print(f"[AntigravityIntegration] Dropping unknown source slot: {source_model!r}")
            continue
        if target in (None, ""):
            continue
        if not isinstance(target, str):
            print(f"[AntigravityIntegration] Dropping non-string mapping target for {source_model!r}")
            continue
        target = target.strip()
        if not target:
            continue
        if not is_known_fn(config_data, target):
            print(
                f"[AntigravityIntegration] Dropping dead mapping target {target!r} "
                f"for {source_model!r}: not a configured combo alias or provider/model."
            )
            continue
        normalized_mappings[source_model] = target

    config_data["antigravity_integration"] = {
        "enabled": enabled,
        "mappings": normalized_mappings,
    }
    if "custom_models" in integration:
        config_data["antigravity_integration"]["custom_models"] = _hook(
            "_validate_app_custom_models", _validate_app_custom_models
        )(config_data, integration["custom_models"])
    if "quota_saver" in integration:
        qs_validated = _hook(
            "_validate_antigravity_quota_saver_config", _validate_antigravity_quota_saver_config
        )(config_data, integration["quota_saver"])
        config_data["antigravity_integration"]["quota_saver"] = qs_validated
        if "pytest" not in sys.modules:
            _hook("_sync_persistent_quota_saver_state", _sync_persistent_quota_saver_state)(qs_validated)
    if "ls_components" in integration:
        config_data["antigravity_integration"]["ls_components"] = _hook(
            "_validate_ls_components_config", _validate_ls_components_config
        )(integration["ls_components"])
    return config_data


def _validate_antigravity_quota_saver_config(config_data: dict, raw_qs) -> dict:
    if raw_qs is None:
        raw_qs = {}
    if not isinstance(raw_qs, dict):
        raise ValueError("antigravity_integration.quota_saver must be an object.")
    enabled = bool(raw_qs.get("enabled", True))
    native_hydrogen_offload = bool(raw_qs.get("native_hydrogen_offload", True))
    mode = str(raw_qs.get("mode", "native_first") or "native_first").strip().lower()
    if mode not in ("native_first", "external_first", "native_only"):
        mode = "native_first"
    _neon_qs_models = (
        "gemini-4-neon-low",
        "gemini-4-neon-medium",
        "gemini-4-neon-high",
        "gemini-4-neon-xhigh",
    )
    fast_native_model = str(raw_qs.get("fast_native_model", "gemini-4-hydrogen-low") or "gemini-4-hydrogen-low").strip()
    if fast_native_model not in (*_neon_qs_models, "gemini-4-hydrogen-low", "gemini-4-hydrogen-medium", "gemini-4-hydrogen-high", "gemini-4-hydrogen-xhigh", "gemini-3-flash", "gemini-2.5-flash"):
        fast_native_model = "gemini-4-hydrogen-low"
    routine_native_model = str(raw_qs.get("routine_native_model", "gemini-4-hydrogen-medium") or "gemini-4-hydrogen-medium").strip()
    if routine_native_model not in (*_neon_qs_models, "gemini-4-hydrogen-medium", "gemini-4-hydrogen-high", "gemini-4-hydrogen-low", "gemini-4-hydrogen-xhigh", "gemini-3-flash", "gemini-2.5-flash"):
        routine_native_model = "gemini-4-hydrogen-medium"
    offload_subagents = bool(raw_qs.get("offload_subagents", True))
    offload_tool_followups = bool(raw_qs.get("offload_tool_followups", False))
    strict_hydrogen_parity = bool(raw_qs.get("strict_hydrogen_parity", True))
    raw_fallbacks = raw_qs.get("fallback_models")
    if raw_fallbacks is None:
        raw_fallbacks = list(_DEFAULT_ANTIGRAVITY_QUOTA_SAVER["fallback_models"])
    if not isinstance(raw_fallbacks, list):
        raise ValueError("quota_saver.fallback_models must be a list.")

    is_known_fn = _hook("_is_known_antigravity_mapping_target", _is_known_antigravity_mapping_target)
    seen_targets = set()
    fallback_models = []
    for item in raw_fallbacks:
        if not isinstance(item, dict):
            continue
        target = str(item.get("target") or "").strip()
        if not target or target in seen_targets:
            continue
        if (config_data.get("combos") or config_data.get("providers")) and not is_known_fn(config_data, target):
            continue
        seen_targets.add(target)
        display_name = str(item.get("display_name") or target).strip() or target
        fb_enabled = bool(item.get("enabled", True))
        fallback_models.append({
            "target": target,
            "display_name": display_name,
            "enabled": fb_enabled,
        })
    return {
        "enabled": enabled,
        "native_hydrogen_offload": native_hydrogen_offload,
        "mode": mode,
        "fast_native_model": fast_native_model,
        "routine_native_model": routine_native_model,
        "offload_subagents": offload_subagents,
        "offload_tool_followups": offload_tool_followups,
        "strict_hydrogen_parity": strict_hydrogen_parity,
        "fallback_models": fallback_models,
    }


def _sync_persistent_quota_saver_state(qs_cfg: dict) -> dict:
    payload = {
        **qs_cfg,
        "strict_parity_contract": {
            "v1internal_sse_framing": True,
            "tool_and_mcp_schema_bridge": True,
            "history_thought_signature_sanitizer": True,
            "claude_gemini_signature_projection": True,
            "intra_native_flash_bucket_cascade": True,
            "context_1m_anti_lobotomy_shaper": True,
            "subagent_invoke_flash_override": bool(qs_cfg.get("offload_subagents", True)),
            "tool_loop_followup_offload": bool(qs_cfg.get("offload_tool_followups", False)),
            "no_unsolicited_chinese_lock": True,
        },
        "offline_bridge_ready": True,
    }
    qs_path = Path(_hook("_QUOTA_SAVER_PERSISTENT_PATH", _QUOTA_SAVER_PERSISTENT_PATH))
    rt_path = Path(_hook("_STUDIO_RUNTIME_STATE_PATH", _STUDIO_RUNTIME_STATE_PATH))
    try:
        qs_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = qs_path.with_suffix(".json.tmp")
        tmp_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_p, qs_path)
    except Exception:
        pass
    try:
        if rt_path.exists():
            rt = json.loads(rt_path.read_text(encoding="utf-8"))
            if isinstance(rt, dict):
                rt.setdefault("optionALayers", {})["smartQuotaSaverRouting"] = bool(qs_cfg.get("enabled", True))
                rt["quotaSaverConfig"] = payload
                tmp_rt = rt_path.with_suffix(".json.tmp")
                tmp_rt.write_text(json.dumps(rt, indent=2), encoding="utf-8")
                os.replace(tmp_rt, rt_path)
    except Exception:
        pass
    return payload


def _validate_app_custom_models(config_data, entries, claude=False):
    if not isinstance(entries, list):
        raise ValueError("custom_models must be a list")
    reserved = _hook("_AG_RESERVED_INDICES", _AG_RESERVED_INDICES)
    is_known_fn = _hook("_is_known_antigravity_mapping_target", _is_known_antigravity_mapping_target)
    protected = (
        {
            entry.get("alias_id")
            for entry in entries
            if isinstance(entry, dict)
            and isinstance(entry.get("alias_id"), str)
            and re.fullmatch(r"claude-bsl-\d+", entry["alias_id"])
        }
        if claude
        else {
            entry["placeholder_index"]
            for entry in entries
            if isinstance(entry, dict)
            and type(entry.get("placeholder_index")) is int
            and 0 <= entry["placeholder_index"] <= 650
            and entry["placeholder_index"] not in reserved
        }
    )
    result, targets, used, aliases = [], set(), set(reserved), set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("custom_models entries must be objects")
        target = entry.get("target")
        if not isinstance(target, str) or not is_known_fn(config_data, target.strip()):
            raise ValueError("Unknown custom model target")
        target = target.strip()
        if target in targets:
            continue
        targets.add(target)
        name, enabled = entry.get("display_name", target), entry.get("enabled", True)
        if not isinstance(name, str) or not isinstance(enabled, bool):
            raise ValueError("Invalid custom model display_name or enabled")
        model = {"target": target, "display_name": name or target, "enabled": enabled}
        if claude:
            alias = entry.get("alias_id", "")
            if not isinstance(alias, str) or not re.fullmatch(r"claude-bsl-\d+", alias) or alias in aliases:
                i = 1
                while f"claude-bsl-{i}" in aliases or f"claude-bsl-{i}" in protected:
                    i += 1
                alias = f"claude-bsl-{i}"
            aliases.add(alias)
            description = entry.get("description", f"BSL Router ({target})")
            if not isinstance(description, str):
                raise ValueError("Invalid custom model description")
            model.update(alias_id=alias, description=description)
        else:
            index = entry.get("placeholder_index")
            if type(index) is not int or not 0 <= index <= 650 or index in used:
                hashed = 5381
                for char in target.lower():
                    hashed = (hashed * 33 + ord(char)) & 0xFFFFFFFF
                index = 400 + hashed % 250
                for _ in range(651):
                    if index not in used and index not in protected:
                        break
                    index = (index + 1) % 651
                else:
                    raise ValueError("No available placeholder indices")
            used.add(index)
            model.update(
                placeholder_index=index,
                slug="custom-" + re.sub(r"[^a-z0-9]+", "-", target.lower()).strip("-"),
            )
        result.append(model)
    return result


def _resolve_antigravity_custom_model(config_data, *selectors):
    for entry in config_data.get("antigravity_integration", {}).get("custom_models", []):
        if not entry.get("enabled", True):
            continue
        index = entry.get("placeholder_index")
        keys = {str(entry.get(k, "")) for k in ("target", "slug", "display_name")}
        if type(index) is int:
            keys.update((f"MODEL_PLACEHOLDER_M{index}", str(1000 + index)))
        keys.discard("")
        for selector in selectors:
            if not isinstance(selector, (str, int)):
                continue
            value = str(selector)
            for prefix in ("models/custom/", "models/"):
                if value.startswith(prefix):
                    value = value[len(prefix):]
                    break
            if value in keys:
                return entry["target"]
    return None


def _validate_claude_code_integration_config(config_data):
    if "claude_code_integration" not in config_data:
        return config_data
    raw = config_data["claude_code_integration"]
    if not isinstance(raw, dict):
        raise ValueError("claude_code_integration must be an object")
    is_known_fn = _hook("_is_known_antigravity_mapping_target", _is_known_antigravity_mapping_target)
    normalized = {}
    for key in ("enabled", "replace_builtin"):
        value = raw.get(key, True)
        if not isinstance(value, bool):
            raise ValueError(f"claude_code_integration.{key} must be boolean")
        normalized[key] = value
    default = raw.get("default_model", "")
    if not isinstance(default, str) or (default and not is_known_fn(config_data, default)):
        raise ValueError("Invalid Claude Code default_model")
    slots = raw.get("tier_slots", {})
    if not isinstance(slots, dict) or any(
        k not in ("opus", "sonnet", "haiku") or not isinstance(v, str) or (v and not is_known_fn(config_data, v))
        for k, v in slots.items()
    ):
        raise ValueError("Invalid Claude Code tier_slots")
    normalized.update(
        default_model=default,
        tier_slots=dict(slots),
        custom_models=_hook("_validate_app_custom_models", _validate_app_custom_models)(
            config_data, raw.get("custom_models", []), True
        ),
    )
    config_data["claude_code_integration"] = normalized
    return config_data


def _claude_code_models(config_data):
    cfg = config_data.get("claude_code_integration", {})
    if not cfg.get("enabled", True):
        return []
    models = [dict(m) for m in cfg.get("custom_models", []) if m.get("enabled", True)]
    default_target = cfg.get("default_model")
    if default_target and not any(m["target"] == default_target for m in models):
        models.append({
            "target": default_target,
            "alias_id": "claude-bsl-tier-default",
            "display_name": default_target,
            "description": f"BSL Router ({default_target})",
            "enabled": True,
        })
    for tier in ("opus", "sonnet", "haiku", "custom"):
        target = (cfg.get("tier_slots") or {}).get(tier)
        alias_id = f"claude-bsl-tier-{tier}"
        if target and not any(m.get("alias_id") == alias_id for m in models):
            models.append({
                "target": target,
                "alias_id": alias_id,
                "display_name": target,
                "description": f"BSL Router ({target})",
                "enabled": True,
            })
    return models


def _resolve_claude_code_alias(config_data, selector):
    for model in _hook("_claude_code_models", _claude_code_models)(config_data):
        if selector in (model["alias_id"], model["target"], model["display_name"]):
            return model["target"]
    cfg = config_data.get("claude_code_integration", {})
    if cfg.get("enabled", True) and selector in ("opus", "sonnet", "haiku"):
        return cfg.get("tier_slots", {}).get(selector)
    return None


def _sync_claude_code_settings(config_data):
    from app.antigravity_patcher import _atomic_write

    claude_settings_override = _hook("_CLAUDE_SETTINGS_PATH", _CLAUDE_SETTINGS_PATH)
    path = Path(claude_settings_override or os.path.join(os.path.expanduser("~"), ".claude", "settings.json"))
    settings = json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else {}
    if not isinstance(settings, dict) or not isinstance(settings.get("env", {}), dict):
        raise ValueError("Claude settings and env must be objects")
    cfg = config_data.get("claude_code_integration", {})
    env = settings.setdefault("env", {})
    models = _hook("_claude_code_models", _claude_code_models)(config_data)
    keys = ["ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY"]
    for prefix in (
        "ANTHROPIC_DEFAULT_OPUS_MODEL",
        "ANTHROPIC_DEFAULT_SONNET_MODEL",
        "ANTHROPIC_DEFAULT_HAIKU_MODEL",
        "ANTHROPIC_CUSTOM_MODEL_OPTION",
    ):
        keys.extend((prefix, prefix + "_NAME", prefix + "_DESCRIPTION"))
    if cfg.get("enabled", True) and models:
        server = config_data.get("server", {})
        api_keys = server.get("api_keys") or []
        env.update(
            ANTHROPIC_BASE_URL=f"http://127.0.0.1:{server.get('port', 6969)}",
            ANTHROPIC_AUTH_TOKEN=api_keys[0] if api_keys else "sk-bsl-local",
            CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY="1",
        )
        default = next(
            (m for m in models if m["alias_id"] == "claude-bsl-tier-default"),
            next((m for m in models if m["target"] == cfg.get("default_model")), models[0]),
        )
        settings["model"] = default["alias_id"]
        for tier in ("opus", "sonnet", "haiku", "custom"):
            chosen = next(
                (m for m in models if m["alias_id"] == f"claude-bsl-tier-{tier}"),
                next((m for m in models if m["target"] == cfg.get("tier_slots", {}).get(tier)), default),
            )
            prefix = "ANTHROPIC_CUSTOM_MODEL_OPTION" if tier == "custom" else f"ANTHROPIC_DEFAULT_{tier.upper()}_MODEL"
            env.update({
                prefix: chosen["alias_id"],
                prefix + "_NAME": chosen["display_name"],
                prefix + "_DESCRIPTION": chosen.get("description", ""),
            })
        settings["modelPicker"] = {
            "replaceBuiltInOptions": cfg.get("replace_builtin", True),
            "options": [
                {
                    "model": m["alias_id"],
                    "value": m["alias_id"],
                    "label": m["display_name"],
                    "description": m.get("description") or f"BSL Router -> {m['target']}",
                    "behavesAs": "claude-opus-4-8",
                }
                for m in models
            ],
        }
    else:
        if str(env.get("ANTHROPIC_BASE_URL", "")).startswith("http://127.0.0.1:"):
            for key in keys:
                env.pop(key, None)
        if str(settings.get("model", "")).startswith("claude-bsl-"):
            settings.pop("model", None)
        picker = settings.get("modelPicker", {})
        if isinstance(picker, dict) and any(
            str(m.get("value", "") or m.get("model", "")).startswith("claude-bsl-")
            for m in picker.get("options", [])
        ):
            settings.pop("modelPicker", None)
    _atomic_write(path, (json.dumps(settings, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    if claude_settings_override is None:
        try:
            meta_path = (
                Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local"))
                / "Claude-3p"
                / "configLibrary"
                / "_meta.json"
            )
            if meta_path.exists():
                meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
                applied_id = meta.get("appliedId") if isinstance(meta, dict) else None
                gw_path = meta_path.parent / f"{applied_id}.json" if applied_id else None
                if gw_path and gw_path.exists():
                    gw_cfg = json.loads(gw_path.read_text(encoding="utf-8-sig"))
                    if isinstance(gw_cfg, dict):
                        if cfg.get("enabled", True) and models and cfg.get("replace_builtin", True):
                            gw_cfg["inferenceModels"] = [
                                {"name": m["alias_id"], "labelOverride": m["display_name"], "maxEffort": "max"}
                                for m in models
                            ]
                        else:
                            gw_cfg.pop("inferenceModels", None)
                        _atomic_write(gw_path, (json.dumps(gw_cfg, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
        except Exception:
            pass
    return {"ok": True, "path": str(path), "enabled": cfg.get("enabled", True), "models": len(models)}


def _integration_endpoint_url() -> str:
    config = _hook("cs_get_config", cs_get_config)()
    port = config.get("server", {}).get("port", 6969) if isinstance(config, dict) else 6969
    return f"http://127.0.0.1:{port}"


def _antigravity_integration_status_payload(config_data=None) -> dict:
    integration = _hook("_antigravity_integration_settings", _antigravity_integration_settings)(config_data)
    enabled = integration["enabled"]
    mapping_count = len(integration["mappings"])
    diagnostics = (
        "Mapped inference slots route through BSL; unmapped slots use native Google inference only when Antigravity forwards Google credentials."
        if enabled
        else "Integration is stopped. Requests sent to BSL require forwarded Google credentials for native Google inference."
    )
    return {
        "ok": True,
        "enabled": enabled,
        "state": "running" if enabled else "stopped",
        "endpoint": _hook("_integration_endpoint_url", _integration_endpoint_url)(),
        "mapping_count": mapping_count,
        "native_fallback": "Google Cloud Code",
        "diagnostics": diagnostics,
    }
