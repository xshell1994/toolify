# SPDX-License-Identifier: GPL-3.0-or-later
#
# Toolify: Empower any LLM with function calling capabilities.
# Copyright (C) 2025 FunnyCups (https://github.com/funnycups)

import os
import re
import json
import uuid
import asyncio
import httpx
import secrets
import string
import traceback
import time
import random
import hashlib
import logging
import tiktoken
import xml.etree.ElementTree as ET
from typing import List, Dict, Any, Optional, Literal, Union

from fastapi import FastAPI, Request, Header, HTTPException, Depends
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ValidationError

from config_loader import config_loader

logger = logging.getLogger(__name__)

# Token Counter for counting tokens
class TokenCounter:
    """Token counter using tiktoken"""
    
    # Model prefix to encoding mapping (from tiktoken source)
    MODEL_PREFIX_TO_ENCODING = {
        "o1-": "o200k_base",
        "o3-": "o200k_base",
        "o4-mini-": "o200k_base",
        # chat
        "gpt-5-": "o200k_base",
        "gpt-4.5-": "o200k_base",
        "gpt-4.1-": "o200k_base",
        "chatgpt-4o-": "o200k_base",
        "gpt-4o-": "o200k_base",
        "gpt-4-": "cl100k_base",
        "gpt-3.5-turbo-": "cl100k_base",
        "gpt-35-turbo-": "cl100k_base",  # Azure deployment name
        "gpt-oss-": "o200k_harmony",
        # fine-tuned
        "ft:gpt-4o": "o200k_base",
        "ft:gpt-4": "cl100k_base",
        "ft:gpt-3.5-turbo": "cl100k_base",
        "ft:davinci-002": "cl100k_base",
        "ft:babbage-002": "cl100k_base",
    }
    
    def __init__(self):
        self.encoders = {}
    
    def get_encoder(self, model: str):
        """Get or create encoder for the model"""
        if model not in self.encoders:
            encoding = None
            
            # First try to get encoding from model name directly
            try:
                self.encoders[model] = tiktoken.encoding_for_model(model)
                return self.encoders[model]
            except KeyError:
                pass
            
            # Try to find encoding by prefix matching
            for prefix, enc_name in self.MODEL_PREFIX_TO_ENCODING.items():
                if model.startswith(prefix):
                    encoding = enc_name
                    break
            
            # Default to o200k_base for newer models
            if encoding is None:
                logger.warning(f"Model {model} not found in prefix mapping, using o200k_base encoding")
                encoding = "o200k_base"
            
            try:
                self.encoders[model] = tiktoken.get_encoding(encoding)
            except Exception as e:
                logger.warning(f"Failed to get encoding {encoding} for model {model}: {e}. Falling back to cl100k_base")
                self.encoders[model] = tiktoken.get_encoding("cl100k_base")
                
        return self.encoders[model]
    
    def count_tokens(self, messages: list, model: str = "gpt-3.5-turbo") -> int:
        """Count tokens in message list"""
        encoder = self.get_encoder(model)
        
        # All modern chat models use similar token counting
        return self._count_chat_tokens(messages, encoder, model)
    
    def _count_chat_tokens(self, messages: list, encoder, model: str) -> int:
        """Accurate token calculation for chat models
        
        Based on OpenAI's token counting documentation:
        - Each message has a fixed overhead
        - Content tokens are counted per message
        - Special tokens for message formatting
        """
        # Token overhead varies by model
        if model.startswith(("gpt-3.5-turbo", "gpt-35-turbo")):
            # gpt-3.5-turbo uses different message overhead
            tokens_per_message = 4  # <|start|>role<|separator|>content<|end|>
            tokens_per_name = -1    # Name is omitted if not present
        else:
            # Most models including gpt-4, gpt-4o, o1, etc.
            tokens_per_message = 3
            tokens_per_name = 1
        
        num_tokens = 0
        for message in messages:
            num_tokens += tokens_per_message
            
            # Count tokens for each field in the message
            for key, value in message.items():
                if key == "content":
                    # Handle case where content might be a list (multimodal messages)
                    if isinstance(value, list):
                        for item in value:
                            if isinstance(item, dict) and item.get("type") == "text":
                                content_text = item.get("text", "")
                                num_tokens += len(encoder.encode(content_text, disallowed_special=()))
                            # Note: Image tokens are not counted here as they have fixed costs
                    elif isinstance(value, str):
                        num_tokens += len(encoder.encode(value, disallowed_special=()))
                elif key == "name":
                    num_tokens += tokens_per_name
                    if isinstance(value, str):
                        num_tokens += len(encoder.encode(value, disallowed_special=()))
                elif key == "role":
                    # Role is already counted in tokens_per_message
                    pass
                elif isinstance(value, str):
                    # Other string fields
                    num_tokens += len(encoder.encode(value, disallowed_special=()))
        
        # Every reply is primed with assistant role
        num_tokens += 3
        return num_tokens
    
    def count_text_tokens(self, text: str, model: str = "gpt-3.5-turbo") -> int:
        """Count tokens in plain text"""
        encoder = self.get_encoder(model)
        return len(encoder.encode(text, disallowed_special=()))

# Global token counter instance
token_counter = TokenCounter()

def generate_random_trigger_signal() -> str:
    """Generate a random, self-closing trigger signal like <Function_AB1c_Start/>."""
    chars = string.ascii_letters + string.digits
    random_str = ''.join(secrets.choice(chars) for _ in range(4))
    return f"<Function_{random_str}_Start/>"

try:
    app_config = config_loader.load_config()
    
    log_level_str = app_config.features.log_level
    if log_level_str == "DISABLED":
        log_level = logging.CRITICAL + 1
    else:
        log_level = getattr(logging, log_level_str, logging.INFO)
    
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    logger.info(f"✅ Configuration loaded successfully: {config_loader.config_path}")
    logger.info(f"📊 Configured {len(app_config.upstream_services)} upstream services")
    logger.info(f"🔑 Configured {len(app_config.client_authentication.allowed_keys)} client keys")
    MODEL_TO_SERVICE_MAPPING, ALIAS_MAPPING = config_loader.get_model_to_service_mapping()
    DEFAULT_SERVICE = config_loader.get_default_service()
    ALLOWED_CLIENT_KEYS = config_loader.get_allowed_client_keys()
    GLOBAL_TRIGGER_SIGNAL = generate_random_trigger_signal()
    
    logger.info(f"🎯 Configured {len(MODEL_TO_SERVICE_MAPPING)} model mappings")
    if ALIAS_MAPPING:
        logger.info(f"🔄 Configured {len(ALIAS_MAPPING)} model aliases: {list(ALIAS_MAPPING.keys())}")
    if DEFAULT_SERVICE:
        logger.info(f"🔄 Default service: {DEFAULT_SERVICE['name']}")
    else:
        logger.info("🔄 Default service: (none — unmatched model names are rejected)")
    
except Exception as e:
    logger.error(f"❌ Configuration loading failed: {type(e).__name__}")
    logger.error(f"❌ Error details: {str(e)}")
    logger.error("💡 Please ensure config.yaml file exists and is properly formatted")
    exit(1)
def build_tool_call_index_from_messages(messages: List[Dict[str, Any]]) -> Dict[str, Dict[str, str]]:
    """
    Build tool_call_id -> {name, arguments} index from message history.
    This replaces the server-side mapping by extracting tool calls from assistant messages.
    
    Args:
        messages: List of message dicts from the request
        
    Returns:
        Dict mapping tool_call_id to {name, arguments}
    """
    index = {}
    for msg in messages:
        if isinstance(msg, dict) and msg.get("role") == "assistant":
            tool_calls = msg.get("tool_calls")
            if tool_calls and isinstance(tool_calls, list):
                for tc in tool_calls:
                    if isinstance(tc, dict):
                        tc_id = tc.get("id")
                        func = tc.get("function", {})
                        if tc_id and isinstance(func, dict):
                            name = func.get("name", "")
                            arguments = func.get("arguments", "{}")
                            if not isinstance(arguments, str):
                                try:
                                    arguments = json.dumps(arguments, ensure_ascii=False)
                                except Exception:
                                    arguments = str(arguments)

                            if name:
                                index[tc_id] = {
                                    "name": name,
                                    "arguments": arguments
                                }
                                logger.debug(f"🔧 Indexed tool_call_id: {tc_id} -> {name}")
    
    logger.debug(f"🔧 Built tool_call index with {len(index)} entries")
    return index

def get_fc_error_retry_prompt(original_response: str, error_details: str) -> str:
    custom_template = app_config.features.fc_error_retry_prompt_template
    if custom_template:
        return custom_template.format(
            original_response=original_response,
            error_details=error_details
        )
    
    return f"""Your previous response attempted to make a function call but the format was invalid or could not be parsed.

**Your original response:**
```
{original_response}
```

**Error details:**
{error_details}

**Instructions:**
Please retry and output the function call in EXACTLY the format the system prompt specifies.
Remember:
1. Start with the trigger signal on its own line
2. If the system prompt shows <function_calls> XML: immediately follow the trigger with that block,
   use <args_json> with valid JSON for parameters, and put no text after </function_calls>
3. If the system prompt shows a single-line JSON: output the trigger signal and then exactly one
   line of {{"tool_calls":[{{"name":"TOOL_NAME","arguments":{{...}}}}]}} and nothing else
4. Do not add any text before or after the call

Please provide the corrected function call now. DO NOT OUTPUT ANYTHING ELSE."""


_UNKNOWN_TOOL_RE = re.compile(r"unknown tool '([^']+)'")


def _unknown_tool_name(validation_error: str | None) -> str | None:
    """Extract the invented tool name from validate_parsed_tools()'s error string."""
    if not validation_error:
        return None
    m = _UNKNOWN_TOOL_RE.search(validation_error)
    return m.group(1) if m else None


def _allowed_tool_names(tools: Optional[List["Tool"]]) -> List[str]:
    return [t.function.name for t in (tools or []) if t and t.function and t.function.name]


def _unknown_tool_correction(name: str, tools: Optional[List["Tool"]]) -> str:
    """Point out the invented tool name and force a choice from the real list.

    The old retry echoed the whole bad reply back as an assistant message *and*
    pasted it inside the retry prompt, so the model saw e.g. `create_bot` twice
    and repeated it for all three attempts. Here the bad block is never echoed.
    """
    names = _allowed_tool_names(tools)
    listing = ", ".join(names) if names else "(none)"
    ask_hint = (
        " If no listed tool can do what the task needs, call `ask_user` to ask how to proceed."
        if "ask_user" in names
        else ""
    )
    return (
        f"Your previous tool call used a tool that does NOT exist: `{name}`.\n"
        f"It is not in the available tool list, so it will be rejected again.\n"
        f"Available tools are exactly: {listing}.\n"
        f"Never invent or guess a tool name.{ask_hint}\n"
        f"Now output one complete, correct tool call using only a listed tool."
    )


def _build_fc_retry_messages(
    messages: List[Dict[str, Any]],
    current_content: str,
    failure_type: str,
    error_details: str,
    tools: Optional[List["Tool"]],
    retry_prompt: str,
) -> List[Dict[str, Any]]:
    """Build the retry conversation without reinforcing a bad tool name."""
    unknown = _unknown_tool_name(error_details)
    if unknown:
        return messages + [
            {"role": "user", "content": _unknown_tool_correction(unknown, tools)}
        ]
    return messages + [
        {"role": "assistant", "content": current_content},
        {"role": "user", "content": retry_prompt},
    ]


def _fc_fallback_models(upstream: Dict[str, Any]) -> List[str]:
    """Configured retry models that actually belong to this upstream."""
    configured = getattr(app_config.features, "fc_retry_fallback_models", None) or []
    allowed = set(upstream.get("models") or [])
    return [m for m in configured if m in allowed]


def _retry_model_for_attempt(model: str, attempt: int, fallbacks: List[str]) -> str:
    """First attempt keeps the requested model; later attempts rotate fallbacks."""
    if attempt > 0 and fallbacks:
        return fallbacks[(attempt - 1) % len(fallbacks)]
    return model


def _schema_type_name(v: Any) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "boolean"
    if isinstance(v, int) and not isinstance(v, bool):
        return "integer"
    if isinstance(v, float):
        return "number"
    if isinstance(v, str):
        return "string"
    if isinstance(v, list):
        return "array"
    if isinstance(v, dict):
        return "object"
    return type(v).__name__


def _validate_value_against_schema(value: Any, schema: Dict[str, Any], path: str = "args", depth: int = 0) -> List[str]:
    """Best-effort JSON Schema validation for tool arguments.

    Intentional subset:
    - type, properties, required, additionalProperties
    - items (array)
    - enum, const
    - anyOf/oneOf/allOf (basic)
    - pattern/minLength/maxLength (string)

    Returns a list of human-readable errors.
    """
    if schema is None:
        schema = {}
    if depth > 8:
        return []  # prevent pathological recursion

    errors: List[str] = []

    # Combinators
    if isinstance(schema.get("allOf"), list):
        for idx, sub in enumerate(schema["allOf"]):
            errors.extend(_validate_value_against_schema(value, sub or {}, f"{path}.allOf[{idx}]", depth + 1))
        return errors

    if isinstance(schema.get("anyOf"), list):
        option_errors = [
            _validate_value_against_schema(value, sub or {}, path, depth + 1)
            for sub in schema["anyOf"]
        ]
        if not any(len(e) == 0 for e in option_errors):
            errors.append(f"{path}: value does not satisfy anyOf options")
        return errors

    if isinstance(schema.get("oneOf"), list):
        option_errors = [
            _validate_value_against_schema(value, sub or {}, path, depth + 1)
            for sub in schema["oneOf"]
        ]
        ok_count = sum(1 for e in option_errors if len(e) == 0)
        if ok_count != 1:
            errors.append(f"{path}: value must satisfy exactly one oneOf option (matched {ok_count})")
        return errors

    # enum/const
    if "const" in schema:
        if value != schema.get("const"):
            errors.append(f"{path}: expected const={schema.get('const')!r}, got {value!r}")
            return errors

    enum_vals = schema.get("enum")
    if isinstance(enum_vals, list):
        if value not in enum_vals:
            errors.append(f"{path}: expected one of {enum_vals!r}, got {value!r}")
            return errors

    stype = schema.get("type")
    if stype is None:
        # If schema omits type but has object keywords, treat as object.
        if any(k in schema for k in ("properties", "required", "additionalProperties")):
            stype = "object"

    # type checks
    def _type_ok(t: str) -> bool:
        if t == "object":
            return isinstance(value, dict)
        if t == "array":
            return isinstance(value, list)
        if t == "string":
            return isinstance(value, str)
        if t == "boolean":
            return isinstance(value, bool)
        if t == "integer":
            return isinstance(value, int) and not isinstance(value, bool)
        if t == "number":
            return (isinstance(value, (int, float)) and not isinstance(value, bool))
        if t == "null":
            return value is None
        return True

    if isinstance(stype, str):
        if not _type_ok(stype):
            errors.append(f"{path}: expected type '{stype}', got '{_schema_type_name(value)}'")
            return errors
    elif isinstance(stype, list):
        if not any(_type_ok(t) for t in stype if isinstance(t, str)):
            errors.append(f"{path}: expected type in {stype!r}, got '{_schema_type_name(value)}'")
            return errors

    # string constraints
    if isinstance(value, str):
        min_len = schema.get("minLength")
        max_len = schema.get("maxLength")
        if isinstance(min_len, int) and len(value) < min_len:
            errors.append(f"{path}: string shorter than minLength={min_len}")
        if isinstance(max_len, int) and len(value) > max_len:
            errors.append(f"{path}: string longer than maxLength={max_len}")
        pat = schema.get("pattern")
        if isinstance(pat, str):
            try:
                if re.search(pat, value) is None:
                    errors.append(f"{path}: string does not match pattern {pat!r}")
            except re.error:
                # ignore invalid patterns in schema
                pass

    # object
    if isinstance(value, dict):
        props = schema.get("properties")
        if props is None:
            props = {}
        if not isinstance(props, dict):
            props = {}
        required = schema.get("required")
        if required is None:
            required = []
        if not isinstance(required, list):
            required = []
        required = [k for k in required if isinstance(k, str)]

        for k in required:
            if k not in value:
                errors.append(f"{path}: missing required property '{k}'")

        additional = schema.get("additionalProperties", True)

        for k, v in value.items():
            if k in props:
                errors.extend(_validate_value_against_schema(v, props.get(k) or {}, f"{path}.{k}", depth + 1))
            else:
                if additional is False:
                    errors.append(f"{path}: unexpected property '{k}'")
                elif isinstance(additional, dict):
                    errors.extend(_validate_value_against_schema(v, additional, f"{path}.{k}", depth + 1))

    # array
    if isinstance(value, list):
        items = schema.get("items")
        if isinstance(items, dict):
            for i, v in enumerate(value):
                errors.extend(_validate_value_against_schema(v, items, f"{path}[{i}]", depth + 1))

    return errors


def validate_parsed_tools(parsed_tools: List[Dict[str, Any]], tools: List["Tool"]) -> Optional[str]:
    """Validate parsed tool calls against declared tools definitions.

    Returns a single error string if invalid, else None.
    """
    tools = tools or []
    allowed = {t.function.name: (t.function.parameters or {}) for t in tools if t and t.function and t.function.name}
    allowed_names = sorted(list(allowed.keys()))

    # Models frequently mangle tool-name casing (e.g. emitting "Read" for a registered
    # "read"). Map any case-insensitive match back to the registered spelling before
    # validating, so the caller receives a tool_calls name it actually declared.
    canonical = {name.lower(): name for name in allowed}
    for call in parsed_tools or []:
        name = (call or {}).get("name")
        if isinstance(name, str) and name and name not in allowed:
            fixed = canonical.get(name.strip().lower())
            if fixed:
                call["name"] = fixed

    for idx, call in enumerate(parsed_tools or []):
        name = (call or {}).get("name")
        args = (call or {}).get("args")

        if not isinstance(name, str) or not name:
            return f"Tool call #{idx + 1}: missing tool name"

        if name not in allowed:
            return (
                f"Tool call #{idx + 1}: unknown tool '{name}'. "
                f"Allowed tools: {allowed_names}"
            )

        if not isinstance(args, dict):
            return f"Tool call #{idx + 1} '{name}': arguments must be a JSON object, got {_schema_type_name(args)}"

        schema = allowed[name] or {}
        errs = _validate_value_against_schema(args, schema, path=f"{name}")
        if errs:
            # Keep message short but actionable
            preview = "; ".join(errs[:6])
            more = f" (+{len(errs) - 6} more)" if len(errs) > 6 else ""
            return f"Tool call #{idx + 1} '{name}': schema validation failed: {preview}{more}"

    return None


def _prompt_schema_type_name(schema: Any) -> str:
    """Return a compact type label for prompt display."""
    if not isinstance(schema, dict):
        return "any"

    stype = schema.get("type")
    if isinstance(stype, str):
        return stype
    if isinstance(stype, list):
        parts = [t for t in stype if isinstance(t, str)]
        return " | ".join(parts) if parts else "any"

    if any(k in schema for k in ("properties", "required", "additionalProperties")):
        return "object"
    if "items" in schema:
        return "array"
    if isinstance(schema.get("anyOf"), list):
        return "anyOf"
    if isinstance(schema.get("oneOf"), list):
        return "oneOf"
    if isinstance(schema.get("allOf"), list):
        return "allOf"

    return "any"


def _prompt_schema_dump(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False)
    except Exception:
        return str(value)


def _collect_prompt_schema_constraints(schema: Dict[str, Any]) -> Dict[str, Any]:
    constraints: Dict[str, Any] = {}

    for key in [
        "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum",
        "minLength", "maxLength", "pattern", "format",
        "minItems", "maxItems", "uniqueItems",
        "minProperties", "maxProperties", "multipleOf"
    ]:
        if key in schema:
            constraints[key] = schema.get(key)

    if _prompt_schema_type_name(schema) == "array":
        items = schema.get("items") or {}
        if isinstance(items, dict):
            item_type = _prompt_schema_type_name(items)
            if item_type != "any":
                constraints["items.type"] = item_type

    return constraints


def _append_prompt_schema_body(
    lines: List[str],
    schema: Any,
    is_required: Optional[bool],
    indent_level: int,
    depth: int = 0
) -> None:
    schema_dict = schema if isinstance(schema, dict) else {}
    indent = "  " * indent_level

    if depth > 8:
        lines.append(f"{indent}- note: nested schema omitted after depth 8")
        return

    lines.append(f"{indent}- type: {_prompt_schema_type_name(schema_dict)}")
    if is_required is not None:
        lines.append(f"{indent}- required: {'Yes' if is_required else 'No'}")

    description = schema_dict.get("description")
    if description:
        lines.append(f"{indent}- description: {description}")

    enum_vals = schema_dict.get("enum")
    if enum_vals is not None:
        lines.append(f"{indent}- enum: {_prompt_schema_dump(enum_vals)}")

    if "const" in schema_dict:
        lines.append(f"{indent}- const: {_prompt_schema_dump(schema_dict.get('const'))}")

    default_val = schema_dict.get("default")
    if default_val is not None:
        lines.append(f"{indent}- default: {_prompt_schema_dump(default_val)}")

    examples_val = schema_dict.get("examples") or schema_dict.get("example")
    if examples_val is not None:
        lines.append(f"{indent}- examples: {_prompt_schema_dump(examples_val)}")

    constraints = _collect_prompt_schema_constraints(schema_dict)
    if constraints:
        lines.append(f"{indent}- constraints: {_prompt_schema_dump(constraints)}")

    props_raw = schema_dict.get("properties")
    props = props_raw if isinstance(props_raw, dict) else {}

    required_raw = schema_dict.get("required")
    required_list = required_raw if isinstance(required_raw, list) else []
    required_list = [k for k in required_list if isinstance(k, str)]
    if required_list:
        lines.append(f"{indent}- required properties: {', '.join(required_list)}")

    if props:
        lines.append(f"{indent}- properties:")
        for child_name, child_schema in props.items():
            child_indent = "  " * (indent_level + 1)
            child_name_text = str(child_name)
            lines.append(f"{child_indent}- {child_name_text}:")
            _append_prompt_schema_body(
                lines,
                child_schema,
                child_name_text in required_list,
                indent_level + 2,
                depth + 1
            )

    items = schema_dict.get("items")
    if isinstance(items, dict):
        lines.append(f"{indent}- items:")
        _append_prompt_schema_body(lines, items, None, indent_level + 1, depth + 1)
    elif isinstance(items, list) and items:
        lines.append(f"{indent}- items:")
        for idx, item_schema in enumerate(items):
            item_indent = "  " * (indent_level + 1)
            lines.append(f"{item_indent}- item[{idx}]:")
            _append_prompt_schema_body(lines, item_schema, None, indent_level + 2, depth + 1)

    additional = schema_dict.get("additionalProperties", True)
    if additional is False:
        lines.append(f"{indent}- additionalProperties: false")
    elif isinstance(additional, dict):
        lines.append(f"{indent}- additionalProperties:")
        _append_prompt_schema_body(lines, additional, None, indent_level + 1, depth + 1)

    for keyword in ("anyOf", "oneOf", "allOf"):
        options = schema_dict.get(keyword)
        if isinstance(options, list) and options:
            lines.append(f"{indent}- {keyword}:")
            for idx, option_schema in enumerate(options, start=1):
                option_indent = "  " * (indent_level + 1)
                lines.append(f"{option_indent}- option {idx}:")
                _append_prompt_schema_body(
                    lines,
                    option_schema,
                    None,
                    indent_level + 2,
                    depth + 1
                )


async def attempt_fc_parse_with_retry(
    content: str,
    trigger_signal: str,
    messages: List[Dict[str, Any]],
    upstream_url: str,
    headers: Dict[str, str],
    model: str,
    tools: List["Tool"],
    timeout: int,
    fallbacks: Optional[List[str]] = None,
) -> Optional[List[Dict[str, Any]]]:
    """
    Attempt to parse function calls from content. If parsing fails and retry is enabled,
    send error details back to the model for correction.
    
    Returns parsed tool calls or None if parsing ultimately fails.
    """
    def _parse_and_validate(current_content: str) -> tuple[Optional[List[Dict[str, Any]]], Optional[str]]:
        parsed = parse_function_calls_xml(current_content, trigger_signal)
        if not parsed:
            return None, None
        validation_error = validate_parsed_tools(parsed, tools)
        if validation_error:
            return None, validation_error
        return parsed, None

    if not app_config.features.enable_fc_error_retry:
        parsed, _err = _parse_and_validate(content)
        return parsed
    
    max_attempts = app_config.features.fc_error_retry_max_attempts
    current_content = content
    current_messages = messages.copy()
    
    for attempt in range(max_attempts):
        parsed_tools, validation_error = _parse_and_validate(current_content)

        if parsed_tools:
            if attempt > 0:
                logger.info(f"✅ Function call parsing succeeded on retry attempt {attempt + 1}")
            return parsed_tools
        
        # Avoid retrying when the trigger only appears inside think blocks.
        # Dialects that carry no trigger of their own (Spark's <tool_call>,
        # DeepSeek's DSML) still deserve a retry: they were already given a
        # parse attempt above, and refusing them is what turned recoverable
        # malformed calls into empty responses.
        if not _should_attempt_fc_retry(current_content, trigger_signal):
            logger.debug(
                "Streaming retry: no trigger, no DSML and no <tool_call> "
                "found outside think blocks; aborting retry"
            )
            return None
        
        if attempt >= max_attempts - 1:
            logger.warning(f"⚠️ Function call parsing failed after {max_attempts} attempts")
            return None
        
        # Classify the failure type to choose the right retry strategy
        failure_type = _classify_fc_failure(current_content, trigger_signal)
        if failure_type == "no_fc":
            return None

        error_details = validation_error or _diagnose_fc_parse_error(current_content, trigger_signal)

        if failure_type == "truncated":
            # Output was cut off — ask model to continue from where it stopped
            retry_prompt = get_fc_continuation_prompt(current_content, error_details)
            logger.info(f"🔄 Function call output truncated, requesting continuation {attempt + 2}/{max_attempts}")
        else:
            # Syntax error with closed tags — ask model to rewrite entirely
            retry_prompt = get_fc_error_retry_prompt(current_content, error_details)
            logger.info(f"🔄 Function call syntax error, requesting rewrite {attempt + 2}/{max_attempts}")
        logger.debug(f"🔧 Failure type: {failure_type}, error details: {error_details}")
        
        retry_messages = _build_fc_retry_messages(
            current_messages, current_content, failure_type, error_details, tools, retry_prompt
        )
        
        retry_model = _retry_model_for_attempt(model, attempt, fallbacks or [])
        if retry_model != model:
            logger.info(f"🔄 FC retry switching model: {model} -> {retry_model}")

        try:
            retry_response = await http_client.post(
                upstream_url,
                json={"model": retry_model, "messages": retry_messages, "stream": False},
                headers=headers,
                timeout=timeout
            )
            retry_response.raise_for_status()
            retry_json = retry_response.json()
            
            if retry_json.get("choices") and len(retry_json["choices"]) > 0:
                retry_content = retry_json["choices"][0].get("message", {}).get("content", "")
                logger.debug(f"🔧 Received retry response, length: {len(retry_content)}")

                if failure_type == "truncated" and _is_continuation_response(retry_content, trigger_signal):
                    # Model chose Option A: continuation — merge with truncated content
                    current_content = _merge_truncated_and_continuation(current_content, retry_content)
                    logger.info(f"🔧 Merged continuation, total length: {len(current_content)}")
                else:
                    # Model chose Option B (full rewrite) or it was a syntax_error retry
                    current_content = retry_content

                current_messages = retry_messages
            else:
                logger.warning(f"⚠️ Retry response has no valid choices")
                return None
                
        except Exception as e:
            logger.error(f"❌ Retry request failed: {e}")
            return None
    
    return None


def _diagnose_fc_parse_error(content: str, trigger_signal: str) -> str:
    """Diagnose why function call parsing failed and return error description."""
    errors = []
    
    if trigger_signal not in content:
        if ("<function_call" in content.lower()
                or _has_spark_tool_call(content) or _has_dsml_start(content)
                or _has_kimi_tool_call(content) or _find_bare_json_tool_call(content)
                or _EXTRA_LEAK_RE.search(content) or _has_claude_invoke(content)):
            errors.append(
                "The reply used a tool-call dialect (<tool_call>/<function=…>, DeepSeek DSML, "
                "or a bare <function_calls> block) without the required trigger signal. Rewrite "
                "it as the standard marker block: trigger signal, then "
                "<function_calls><function_call> with <tool> and <args_json>."
            )
            return "; ".join(errors)
        errors.append(f"Trigger signal '{trigger_signal[:30]}...' not found in response")
        return "; ".join(errors)
    
    cleaned = remove_think_blocks(content)
    
    if "<function_calls>" not in cleaned:
        errors.append("Missing <function_calls> tag after trigger signal")
    elif "</function_calls>" not in cleaned:
        errors.append("Missing closing </function_calls> tag")
    
    if "<function_call>" not in cleaned:
        errors.append("No <function_call> blocks found inside <function_calls>")
    elif "</function_call>" not in cleaned:
        errors.append("Missing closing </function_call> tag")
    
    fc_match = re.search(r"<function_calls>([\s\S]*?)</function_calls>", cleaned)
    if fc_match:
        fc_content = fc_match.group(1)
        
        if "<tool>" not in fc_content:
            errors.append("Missing <tool> tag inside function_call")
        
        if "<args_json>" not in fc_content and "<args>" not in fc_content:
            errors.append("Missing <args_json> or <args> tag inside function_call")
        
        args_json_match = re.search(r"<args_json>([\s\S]*?)</args_json>", fc_content)
        if args_json_match:
            args_content = args_json_match.group(1).strip()
            cdata_match = re.search(r"<!\[CDATA\[([\s\S]*?)\]\]>", args_content)
            json_to_parse = cdata_match.group(1) if cdata_match else args_content
            
            try:
                parsed = json.loads(json_to_parse)
                if not isinstance(parsed, dict):
                    errors.append(f"args_json must be a JSON object, got {type(parsed).__name__}")
            except json.JSONDecodeError as e:
                errors.append(f"Invalid JSON in args_json: {str(e)}")
    
    if not errors:
        errors.append("XML structure appears correct but parsing failed for unknown reason")
    
    return "; ".join(errors)


def _classify_fc_failure(content: str, trigger_signal: str) -> str:
    """Classify function call failure type.

    Returns:
        'no_fc' - no trigger signal found outside think blocks
        'truncated' - trigger signal and opening tag found but no closing tag (output was cut off)
        'syntax_error' - tags are closed but content is malformed
    """
    found = detect_dialect(content, trigger_signal)
    if DIALECT_TRIGGER_OUTSIDE_THINK not in found:
        # Trigger-less dialects (Spark's <tool_call>, DeepSeek DSML, and the bare
        # <function_calls> some qwen variants emit without the trigger signal)
        # still deserve a rewrite retry. Judging them "no_fc" aborted the retry
        # loop right after the first parse attempt, so a slightly malformed block
        # went straight to the text passthrough fallback — which clients show as 乱码.
        if found & {
            DIALECT_CANONICAL,
            DIALECT_SPARK,
            DIALECT_ANTML,
            DIALECT_DSML_CONTAINER,
            DIALECT_KIMI,
            DIALECT_TOOLCALL_JSON,
            DIALECT_BARE_JSON,
            DIALECT_EXTRA,
            DIALECT_CLAUDE_INVOKE,
        }:
            low = content.lower()
            has_open = "<function_calls>" in low
            has_close = "</function_calls>" in low
            if has_open and not has_close:
                return "truncated"
            return "syntax_error"
        return "no_fc"

    cleaned = remove_think_blocks(content)
    pos = find_last_trigger_signal_outside_think(cleaned, trigger_signal)
    if pos == -1:
        return "no_fc"

    after_trigger = cleaned[pos:]
    has_open = "<" + "function_calls>" in after_trigger
    has_close = "</" + "function_calls>" in after_trigger

    if not has_open:
        return "syntax_error"
    if has_open and not has_close:
        return "truncated"
    return "syntax_error"


def get_fc_continuation_prompt(truncated_content: str, error_details: str) -> str:
    """Generate a prompt asking the model to continue its truncated function call output."""
    # Show only the tail to save tokens
    tail = truncated_content[-1500:]
    fci_close = "</" + "function_call>"
    fc_close = "</" + "function_calls>"
    return (
        "Your previous response was cut off before the function call XML was complete.\n"
        "\n"
        "**Your truncated response (ending abruptly):**\n"
        "```\n"
        f"{tail}\n"
        "```\n"
        "\n"
        f"**What happened:** {error_details}\n"
        "\n"
        "**You have two options:**\n"
        "\n"
        "**Option A (PREFERRED \u2014 Continue writing):**\n"
        "Output ONLY the exact continuation from where you were cut off. Rules:\n"
        "- Start EXACTLY from the next character after the cutoff point \u2014 do not repeat ANY text, not even a single character\n"
        "- If the cutoff happened mid-word, start from the next character of that word, never repeat the partial character/word\n"
        "- Do NOT output any trigger signal or opening tags that were already present\n"
        f"- End with the proper closing tags ({fci_close}, {fc_close} as needed)\n"
        "- Do NOT add any explanation before or after\n"
        "\n"
        "**Option B (Only if you made an error earlier):**\n"
        "Start fresh with the complete function call from the trigger signal. "
        "Output the trigger signal on its own line, followed by the complete "
        "function_calls block.\n"
        "\n"
        "Choose Option A unless you believe your previous output contained errors that need correction."
    )


def _is_continuation_response(retry_content: str, trigger_signal: str) -> bool:
    """Determine if the model's retry response is a continuation or a full rewrite."""
    cleaned = retry_content.strip()
    if trigger_signal in cleaned:
        return False
    fc_open = "<" + "function_calls>"
    if cleaned.lstrip().startswith(fc_open):
        return False
    return True


def _merge_truncated_and_continuation(truncated: str, continuation: str) -> str:
    """Merge truncated content with its continuation."""
    return truncated.rstrip("\n") + continuation.lstrip("\n")


def format_tool_result_for_ai(tool_name: str, tool_arguments: str, result_content: str) -> str:
    """
    Format tool call results for AI understanding with complete context.
    
    Args:
        tool_name: Name of the tool that was called
        tool_arguments: Arguments passed to the tool (JSON string)
        result_content: Execution result from the tool
        
    Returns:
        Formatted text for upstream model
    """
    formatted_text = f"""Tool execution result:
- Tool name: {tool_name}
- Tool arguments: {tool_arguments}
- Execution result:
<tool_result>
{result_content}
</tool_result>"""
    
    logger.debug(f"🔧 Formatted tool result for {tool_name}")
    return formatted_text

def format_assistant_tool_calls_for_ai(tool_calls: List[Dict[str, Any]], trigger_signal: str) -> str:
    """Format assistant tool calls into AI-readable string format."""
    logger.debug(f"🔧 Formatting assistant tool calls. Count: {len(tool_calls)}")

    def _wrap_cdata(text: str) -> str:
        # Avoid illegal ']]>' sequence inside CDATA by splitting.
        safe = (text or "").replace("]]>", "]]]]><![CDATA[>")
        return f"<![CDATA[{safe}]]>"
    
    xml_calls_parts = []
    for tool_call in tool_calls:
        function_info = tool_call.get("function", {})
        name = function_info.get("name", "")
        arguments_val = function_info.get("arguments", "{}")

        # Strict: assistant.tool_calls must carry JSON-object arguments (or a JSON string representing an object).
        try:
            if isinstance(arguments_val, dict):
                args_dict = arguments_val
            elif isinstance(arguments_val, str):
                parsed = json.loads(arguments_val or "{}")
                if not isinstance(parsed, dict):
                    raise ValueError(f"arguments must be a JSON object, got {type(parsed).__name__}")
                args_dict = parsed
            else:
                raise ValueError(f"arguments must be a JSON object or JSON string, got {type(arguments_val).__name__}")
        except Exception as e:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid assistant.tool_calls arguments for tool '{name}': {e}"
            )

        args_payload = json.dumps(args_dict, ensure_ascii=False)
        xml_call = (
            f"<function_call>\n"
            f"<tool>{name}</tool>\n"
            f"<args_json>{_wrap_cdata(args_payload)}</args_json>\n"
            f"</function_call>"
        )
        xml_calls_parts.append(xml_call)

    all_calls = "\n".join(xml_calls_parts)
    final_str = f"{trigger_signal}\n<function_calls>\n{all_calls}\n</function_calls>"
    
    logger.debug("🔧 Assistant tool calls formatted successfully.")
    return final_str

def get_function_call_prompt_template(trigger_signal: str) -> str:
    """
    Generate prompt template based on dynamic trigger signal
    """
    custom_template = app_config.features.prompt_template
    if custom_template:
        logger.info("🔧 Using custom prompt template from configuration")
        return custom_template.format(
            trigger_signal=trigger_signal,
            tools_list="{tools_list}"
        )
    
    return f"""
You have access to the following available tools to help solve problems:

{{tools_list}}

**IMPORTANT CONTEXT NOTES:**
1. You can call MULTIPLE tools in a single response if needed.
2. Even though you can call multiple tools, you MUST respect the user's later constraints and preferences (e.g., the user may request no tools, only one tool, or a specific tool/workflow).
3. The conversation context may already contain tool execution results from previous function calls. Review the conversation history carefully to avoid unnecessary duplicate tool calls.
4. When tool execution results are present in the context, they will be formatted with XML tags like <tool_result>...</tool_result> for easy identification.
5. This is the ONLY format you can use for tool calls, and any deviation will result in failure.

When you need to use tools, you **MUST** strictly follow this format. Do NOT include any extra text, explanations, or dialogue on the first and second lines of the tool call syntax:

1. When starting tool calls, begin on a new line with exactly:
{trigger_signal}
No leading or trailing spaces, output exactly as shown above. The trigger signal MUST be on its own line and appear only once. Do not output a trigger signal for each tool call.

2. Starting from the second line, **immediately** follow with the complete <function_calls> XML block.

3. For multiple tool calls, include multiple <function_call> blocks within the same <function_calls> wrapper, not separate blocks. Output the trigger signal only once, then one <function_calls> with all <function_call> children.

4. Do not add any text or explanation after the closing </function_calls> tag.

STRICT ARGUMENT KEY RULES:
- You MUST use parameter keys EXACTLY as defined (case- and punctuation-sensitive). Do NOT rename, add, or remove characters.
- If a key starts with a hyphen (e.g., "-i", "-C"), you MUST keep the leading hyphen in the JSON key. Never convert "-i" to "i" or "-C" to "C".
- The <tool> tag must contain the exact name of a tool from the list. Any other tool name is invalid.
- The <args_json> tag must contain a single JSON object with all required arguments for that tool.
- You MAY wrap the JSON content inside <![CDATA[...]]> to avoid XML escaping issues.

CORRECT Example (multiple tool calls):
...response content (optional)...
{trigger_signal}
<function_calls>
    <function_call>
        <tool>Grep</tool>
        <args_json><![CDATA[{{"-i": true, "-C": 2, "path": "."}}]]></args_json>
    </function_call>
    <function_call>
        <tool>search</tool>
        <args_json><![CDATA[{{"keywords": ["Python Document", "how to use python"]}}]]></args_json>
    </function_call>
</function_calls>

INCORRECT Example (extra text + wrong key names — DO NOT DO THIS):
...response content (optional)...
{trigger_signal}
I will call the tools for you.
<function_calls>
    <function_call>
        <tool>Grep</tool>
        <args>
            <i>true</i>
            <C>2</C>
            <path>.</path>
        </args>
    </function_call>
</function_calls>

INCORRECT Example (output non-XML format — DO NOT DO THIS):
...response content (optional)...
```json
{{"files":[{{"path":"system.py"}}]}}
```

Now please be ready to strictly follow the above specifications.
"""

class ToolFunction(BaseModel):
    name: str
    description: Optional[str] = None
    parameters: Dict[str, Any]

class Tool(BaseModel):
    type: Literal["function"]
    function: ToolFunction

class Message(BaseModel):
    role: str
    content: Optional[str] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None
    tool_call_id: Optional[str] = None
    name: Optional[str] = None
    
    class Config:
        extra = "allow"

class ToolChoice(BaseModel):
    type: Literal["function"]
    function: Dict[str, str]

class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[Dict[str, Any]]
    tools: Optional[List[Tool]] = None
    tool_choice: Optional[Union[str, ToolChoice]] = None
    stream: Optional[bool] = False
    stream_options: Optional[Dict[str, Any]] = None
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    top_p: Optional[float] = None
    frequency_penalty: Optional[float] = None
    presence_penalty: Optional[float] = None
    n: Optional[int] = None
    stop: Optional[Union[str, List[str]]] = None
    
    class Config:
        extra = "allow"


def _build_dynamic_example(tool, trigger_signal: str) -> str:
    """基于工具定义生成一段匹配的 few-shot 示例（问题 → 调用 → tool_result → 回答）。

    模板自带的静态示例（如天气）会把模型往示例中的工具上引导；当真实工具与示例
    不符时，模型更易以「该工具不在当前环境」拒绝调用。用请求里的第一个工具生成
    匹配示例可显著提升触发率（ChatGPT 游客态实测 1/5 → 4/5）。
    """
    func = tool.function
    name = func.name or "tool_name"
    description = (func.description or "").strip()
    first_sentence = description.split(". ")[0].rstrip(".")
    if first_sentence:
        question = f"Use {name} to {first_sentence[0].lower()}{first_sentence[1:]}."
    else:
        question = f"Please use {name} to handle my request."

    schema = func.parameters or {}
    props = schema.get("properties") or {}
    required = schema.get("required") or list(props)
    placeholder = {"string": "value", "integer": 0, "number": 0, "boolean": True}
    args = {}
    for key in required:
        ptype = ((props.get(key) or {}).get("type")) or "string"
        args[key] = placeholder.get(ptype, "value")
    args_json = json.dumps(args, ensure_ascii=False)

    return (
        f"User: {question}\n"
        f"Your reply (complete, this marker block only):\n"
        f"{trigger_signal}\n"
        "<function_calls>\n"
        "    <function_call>\n"
        f"        <tool>{name}</tool>\n"
        f"        <args_json><![CDATA[{args_json}]]></args_json>\n"
        "    </function_call>\n"
        "</function_calls>\n"
        "(Next turn the system returns <tool_result>{\"status\": \"ok\"}</tool_result>.)\n"
        "Only then do you answer based on that output."
    )


def _replace_worked_example(prompt_content: str, tool, trigger_signal: str) -> str:
    """把模板中 "## Full worked example" ~ "## Hard rules" 之间的静态示例
    替换为基于 tool 的动态示例。模板没有这两个小节时原样返回。"""
    start_marker = "## Full worked example"
    end_marker = "## Hard rules"
    if start_marker not in prompt_content or end_marker not in prompt_content:
        return prompt_content
    head, _, rest = prompt_content.partition(start_marker)
    _, _, tail = rest.partition(end_marker)
    example = _build_dynamic_example(tool, trigger_signal)
    return f"{head}{start_marker}\n{example}\n\n{end_marker}{tail}"


def generate_function_prompt(tools: List[Tool], trigger_signal: str,
                             example_tool=None, template_override=None) -> tuple[str, str]:
    """
    Generate injected system prompt based on tools definition in client request.
    Returns: (prompt_content, trigger_signal)

    Args:
        example_tool: 用于生成动态 few-shot 示例的工具；默认用 tools[0]。
                      tool_choice 指定了具体工具时传入该工具，示例与强制调用保持一致。
        template_override: 按上游的模板覆盖（upstream_services[].prompt_template）。
                           为 None 时用全局 features.prompt_template。
                           某些上游的模型（如 genspark 的 claude 系）会抵制
                           「你没有内置工具」式强势框架，用中性旧模板反而稳定触发。

    Raises:
        HTTPException: If tool schema validation fails (e.g., required keys not in properties)
    """
    tools_list_str = []
    for i, tool in enumerate(tools):
        func = tool.function
        name = func.name
        description = func.description or ""

        # Robustly read JSON Schema fields + validate basic types
        schema: Dict[str, Any] = func.parameters or {}

        props_raw = schema.get("properties", {})
        if props_raw is None:
            props_raw = {}
        if not isinstance(props_raw, dict):
            raise HTTPException(
                status_code=400,
                detail=f"Tool '{name}': 'properties' must be an object, got {type(props_raw).__name__}"
            )
        props: Dict[str, Any] = props_raw

        required_raw = schema.get("required", [])
        if required_raw is None:
            required_raw = []
        if not isinstance(required_raw, list):
            raise HTTPException(
                status_code=400,
                detail=f"Tool '{name}': 'required' must be a list, got {type(required_raw).__name__}"
            )

        non_string_required = [k for k in required_raw if not isinstance(k, str)]
        if non_string_required:
            raise HTTPException(
                status_code=400,
                detail=f"Tool '{name}': 'required' entries must be strings, got {non_string_required}"
            )

        required_list: List[str] = required_raw

        missing_keys = [key for key in required_list if key not in props]
        if missing_keys:
            raise HTTPException(
                status_code=400,
                detail=f"Tool '{name}': required parameters {missing_keys} are not defined in properties"
            )

        # Brief summary line: name (type)
        params_summary = ", ".join([
            f"{p_name} ({_prompt_schema_type_name(p_info)})" for p_name, p_info in props.items()
        ]) or "None"

        # Build detailed parameter spec for prompt injection (default enabled)
        detail_lines: List[str] = []
        for p_name, p_info in props.items():
            detail_lines.append(f"- {p_name}:")
            _append_prompt_schema_body(
                detail_lines,
                p_info,
                p_name in required_list,
                indent_level=1
            )

        detail_block = "\n".join(detail_lines) if detail_lines else "(no parameter details)"

        desc_block = f"```\n{description}\n```" if description else "None"

        tools_list_str.append(
            f"{i + 1}. <tool name=\"{name}\">\n"
            f"   Description:\n{desc_block}\n"
            f"   Parameters summary: {params_summary}\n"
            f"   Required parameters: {', '.join(required_list) if required_list else 'None'}\n"
            f"   Parameter details:\n{detail_block}"
        )
    
    if template_override:
        logger.info("🔧 Using per-upstream prompt template override")
        prompt_template = template_override.format(
            trigger_signal=trigger_signal,
            tools_list="{tools_list}"
        )
    else:
        prompt_template = get_function_call_prompt_template(trigger_signal)
    prompt_content = prompt_template.replace("{tools_list}", "\n\n".join(tools_list_str))

    # 动态 few-shot 示例：用第一个工具（或 tool_choice 强制的工具）生成匹配示例，
    # 替换模板里的静态示例（关掉：TOOLIFY_DYNAMIC_EXAMPLE=0）
    if tools and os.environ.get("TOOLIFY_DYNAMIC_EXAMPLE", "1").lower() not in ("0", "false", "off", "no"):
        prompt_content = _replace_worked_example(
            prompt_content, example_tool or tools[0], trigger_signal)

    return prompt_content, trigger_signal

def remove_think_blocks(text: str) -> str:
    """
    Temporarily remove all <think>...</think> blocks for XML parsing
    Supports nested think tags
    Note: This function is only used for temporary parsing and does not affect the original content returned to the user
    """
    while '<think>' in text and '</think>' in text:
        start_pos = text.find('<think>')
        if start_pos == -1:
            break
        
        pos = start_pos + 7
        depth = 1
        
        while pos < len(text) and depth > 0:
            if text[pos:pos+7] == '<think>':
                depth += 1
                pos += 7
            elif text[pos:pos+8] == '</think>':
                depth -= 1
                pos += 8
            else:
                pos += 1
        
        if depth == 0:
            text = text[:start_pos] + text[pos:]
        else:
            break
    
    return text

def find_last_trigger_signal_outside_think(text: str, trigger_signal: str) -> int:
    """
    Find the last occurrence position of trigger_signal that is NOT inside any <think>...</think> block.
    Returns -1 if not found.
    """
    if not text or not trigger_signal:
        return -1

    i = 0
    think_depth = 0
    last_pos = -1

    while i < len(text):
        if text.startswith("<think>", i):
            think_depth += 1
            i += 7
            continue

        if text.startswith("</think>", i):
            think_depth = max(0, think_depth - 1)
            i += 8
            continue

        if think_depth == 0 and text.startswith(trigger_signal, i):
            last_pos = i
            # Move forward by 1 to allow overlapping search (not expected, but safe)
            i += 1
            continue

        i += 1

    return last_pos


def find_first_trigger_signal_outside_think(text: str, trigger_signal: str) -> int:
    """
    Find the FIRST occurrence position of trigger_signal that is NOT inside any
    <think>...</think> block. Returns -1 if not found.

    Used to strip the model's pre-tool-call text when several trigger groups are
    present: we must cut from the earliest trigger, otherwise earlier
    trigger+function_calls groups would leak back into the visible content.
    """
    if not text or not trigger_signal:
        return -1

    i = 0
    think_depth = 0

    while i < len(text):
        if text.startswith("<think>", i):
            think_depth += 1
            i += 7
            continue

        if text.startswith("</think>", i):
            think_depth = max(0, think_depth - 1)
            i += 8
            continue

        if think_depth == 0 and text.startswith(trigger_signal, i):
            return i

        i += 1

    return -1


# DeepSeek native DSML token wrappers. Models such as deep-seek-v4.1-flash
# leak their own tool-call syntax instead of the XML protocol Toolify asks for:
#   <｜DSML｜ calls>          <- container open
#   <｜DSML｜ invoke name="X"> <- one tool call
#   <｜DSML｜ parameter name="k">v ... <｜DSML｜ parameter>
#   </｜DSML｜ invoke>
#   </｜DSML｜ calls>
# The vertical-bar characters also appear doubled ("｜｜") in some responses.
# We normalize this into the canonical <function_call><tool>/<args_json> XML.
_DSML_BAR = r"[｜|]{1,4}"
_DSML_TOKEN = r"<" + _DSML_BAR + r"DSML" + _DSML_BAR


_JSON_TOOLCALL_PREFIX = '{"tool_calls"'


def _find_json_tool_calls(text: str) -> "Optional[List[Dict[str, Any]]]":
    """解析纯 JSON 工具调用协议（iFlytek Spark 用这种）：

        {"tool_calls":[{"name":"get_weather","arguments":{"city":"武汉"}}]}

    星火在 XML 标记模板下会写到 `<tool>名字</tool>` 就停住（永远写不完
    `</function_calls>`），换成 JSON 后一次就完整，所以这里必须支持。
    """
    if not text or "tool_calls" not in text:
        return None
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        start = match.start()
        try:
            obj, _ = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        raw_calls = obj.get("tool_calls")
        if not isinstance(raw_calls, list):
            continue
        calls: List[Dict[str, Any]] = []
        for item in raw_calls:
            if not isinstance(item, dict):
                continue
            fn = item.get("function") if isinstance(item.get("function"), dict) else item
            name = fn.get("name") or item.get("tool") or item.get("tool_name")
            if not isinstance(name, str) or not name.strip():
                continue
            args = fn.get("arguments", item.get("arguments", item.get("args", {})))
            if args is None:
                args = {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    continue
            if not isinstance(args, dict):
                continue
            args = _unwrap_args_json_wrapper(args)
            calls.append({"name": name.strip(), "args": args})
        if calls:
            return calls
    return None


def _detect_json_toolcall_start(text: str, pos: int) -> str:
    """在流式 buffer 里识别 JSON 工具调用的开头：match / partial / none。"""
    tail = text[pos:].lstrip()
    if not tail:
        return "partial"
    if tail.startswith(_JSON_TOOLCALL_PREFIX):
        return "match"
    if _JSON_TOOLCALL_PREFIX.startswith(tail):
        return "partial"
    return "none"


def _detect_dsml_start(text: str, pos: int) -> str:
    """Classify a possible DSML token start at `pos`.

    Returns:
      "match"   -> a full DSML open marker (e.g. "<｜DSML｜ calls>") starts here
      "partial" -> text could become a DSML marker with more input (split chunk)
      "none"    -> not a DSML marker

    The DSML marker shape is: '<' + one-or-more bar chars + 'DSML' + bar chars.
    Bars may be full-width (｜) or ASCII (|), sometimes doubled.
    """
    if pos >= len(text) or text[pos] != "<":
        return "none"

    j = pos + 1
    bars = 0
    while j < len(text) and text[j] in "｜|":
        bars += 1
        j += 1

    # Not a bar right after '<': could be a normal tag.
    if bars == 0:
        return "none"
    if bars > 4:
        return "none"

    # Expect literal "DSML" next (case-insensitive).
    tail = text[j:j + 4]
    if len(tail) < 4:
        # Could still be DSML if the prefix so far matches.
        if "DSML".startswith(tail.upper()):
            return "partial"
        return "none"
    if tail.upper() != "DSML":
        return "none"

    # Need the closing bar(s) then optional whitespace + a keyword or '>'.
    k = j + 4
    closing_bars = 0
    while k < len(text) and text[k] in "｜|":
        closing_bars += 1
        k += 1
    if closing_bars == 0:
        # "DSML" seen but no closing bar yet — may complete next chunk.
        if k >= len(text):
            return "partial"
        return "none"
    if k >= len(text):
        return "partial"
    # Skip whitespace before the token body (e.g. "<｜DSML｜ calls>").
    m = k
    while m < len(text) and text[m] in " \t":
        m += 1
    if m >= len(text):
        return "partial"
    if text[m] == ">":
        return "match"
    if text[m].isalpha():
        # Something like "<｜DSML｜ calls>" / "<｜DSML｜ invoke ...".
        return "match"
    return "none"

_SPARK_TOOL_CALL_MARK = "<tool_call>"

def _detect_spark_start(text: str, pos: int) -> str:
    """Classify a possible iFlytek Spark "<tool_call>" marker start at `pos`.

    Spark emits its own dialect with no trigger signal:
        <tool_call>read<arg_key>filePath</arg_key><arg_value>/etc/hostname</arg_value></tool_call>

    Returns:
      "match"   -> the full marker starts here
      "partial" -> text could become the marker with more input (split chunk)
      "none"    -> not the marker
    """
    if pos >= len(text) or text[pos] != "<":
        return "none"
    tail = text[pos:pos + len(_SPARK_TOOL_CALL_MARK)]
    if len(tail) < len(_SPARK_TOOL_CALL_MARK):
        return "partial" if _SPARK_TOOL_CALL_MARK.startswith(tail.lower()) else "none"
    return "match" if tail.lower() == _SPARK_TOOL_CALL_MARK else "none"


_BARE_FC_MARK = "<function_call"


def _detect_bare_fc_start(text: str, pos: int) -> str:
    """Classify a possible trigger-less "<function_calls>" start at `pos`.

    Some models (notably the bailian-mobile/qwen line under very long context)
    drop the random trigger signal but still emit the canonical tool-call XML.
    That block is meant for the tool pipeline, not the user, so it has to be
    recognised even without a trigger. ``parse_function_calls_xml`` already
    accepts trigger-less input; the streaming detector was the gap.

    Returns:
      "match"   -> a "<function_call" marker starts here
      "partial" -> text could become the marker with more input (split chunk)
      "none"    -> not the marker
    """
    if pos >= len(text) or text[pos] != "<":
        return "none"
    tail = text[pos:pos + len(_BARE_FC_MARK)]
    if len(tail) < len(_BARE_FC_MARK):
        return "partial" if _BARE_FC_MARK.startswith(tail.lower()) else "none"
    return "match" if tail.lower() == _BARE_FC_MARK else "none"


# The DSML container close marker comes in two spellings:
#   less-than-slash .. DSML .. space tool_calls greater-than   (what DeepSeek emits)
#   less-than-slash .. DSML .. space calls greater-than        (legacy short form)
# The old regex only accepted the short one, so the early-close path never
# fired for real DeepSeek output.
_DSML_END_RE = re.compile(
    r"</?" + _DSML_BAR + r"DSML" + _DSML_BAR + r"\s*(?:tool_calls|calls)\s*>"
)

_DSML_START_RE = re.compile(
    r"<" + _DSML_BAR + r"DSML" + _DSML_BAR + r"\s*(?:tool_calls|calls)\s*>"
)


def _has_dsml_end(text: str) -> bool:
    """True when a DSML container close marker is present.

    Accepts both the full "tool_calls>" form (what DeepSeek actually emits)
    and the legacy short "calls>" form.
    """
    return bool(text) and "DSML" in text and _DSML_END_RE.search(text) is not None


def _has_dsml_start(text: str) -> bool:
    """True when a DSML tool-call container open marker is present."""
    return bool(text) and "DSML" in text and _DSML_START_RE.search(text) is not None


def _should_attempt_fc_retry(content: str, trigger_signal: str) -> bool:
    """Whether a failed function-call parse is worth retrying.

    A retry only makes sense when the model obviously meant to call a tool.
    That is true when any of these hold:
      * the trigger signal appears outside think blocks
      * the reply carries iFlytek Spark's <tool_call> dialect
      * the reply carries DeepSeek's native DSML tool-call markers

    DSML matters here: DeepSeek never emits the random trigger signal when it
    falls back to its native format, so the old trigger-only guard refused to
    retry exactly the replies that needed rescuing, and the caller ended up
    streaming an empty completion.
    """
    found = detect_dialect(content, trigger_signal)
    if DIALECT_TRIGGER_OUTSIDE_THINK in found or DIALECT_CANONICAL in found:
        return True
    return _dialect_is_tool_call(found)


# ── Tool-protocol leak guard (2026-11-24) ─────────────────────────────────
# 解析失败时，兜底会把上游原文「先透传再 stop」（见补丁二：宁可给原文也不给空响应）。
# 一旦模型把标记写坏（例如混用 DeepSeek DSML 收尾），原文里就带着 trigger signal、
# <function_calls> 之类内部协议，用户看到的便是「乱码」。
# 透传前统一剥掉；剥完什么都不剩时给一句能看懂的话，保证响应不空。

_FC_LEAK_NOTICE = (
    "（上游模型这轮没有生成可解析的工具调用，内部协议标记已隐藏。"
    "请重试；如果反复出现，建议换个模型。）"
)

_GENERIC_TRIGGER_RE = re.compile(r"<Function_[A-Za-z0-9]+_Start\s*/?>", re.IGNORECASE)
_DSML_TOKEN_RE = re.compile(r"</?[｜|]{1,4}DSML[｜|]{1,4}[^>]*>", re.IGNORECASE)
_QWEN_MASK_RE = re.compile(r"<\|/?(?:mask(?:_end|_begin)?|endoftext|im_end|eot_id)\|>", re.IGNORECASE)
_FC_BLOCK_RE = re.compile(
    r"<function_calls\b.*?(?:</function_calls\s*>|</[｜|]{1,4}DSML[｜|]{1,4}[^>]*calls[^>]*>|$)",
    re.IGNORECASE | re.DOTALL,
)
# Trigger-less dialects wrap a whole call in <tool_call>. qwen4-max closes them
# with </function_call> (ANTML/OpenAI hybrid), Spark with </tool_call>; accept
# either, and also the unclosed-to-end-of-string case.
_DIALECT_BLOCK_RE = re.compile(
    r"<tool_call\b.*?(?:</tool_call\s*>|</function(?:_calls?)?>\s*(?:</tool_call\s*>)?|$)",
    re.IGNORECASE | re.DOTALL,
)
_TOOL_PAIR_RE = re.compile(r"<tool>\s*[^<\s]*\s*</tool>", re.IGNORECASE)
_FC_RESIDUAL_TAG_RE = re.compile(
    r"</?(?:function_calls?|function|args_json|tool(?:_call)?|invoke|parameter)\b[^>]*>", re.IGNORECASE
)


# ── Dialect detection: the single source of truth (2026-11-25) ─────────────
# 同一个方言以前在 retry / classify / leak / sanitize 四处分头判定。新增一种方言
# 只要漏改一处，就会出现「检测认了、清理没认」——qwen4-max 混写 ANTML 那次就是
# 这样把标记原文漏给用户的。这里只回答一个事实问题：文本里出现了哪些方言标记？
# 该重试、该判哪种失败、该不该清理，由消费者基于这个集合自行决定。
DIALECT_TRIGGER = "trigger"
DIALECT_TRIGGER_OUTSIDE_THINK = "trigger-outside-think"
DIALECT_GENERIC_TRIGGER = "generic-trigger"
DIALECT_CANONICAL = "canonical"
DIALECT_TOOL_CALL = "tool-call"
DIALECT_SPARK = "spark"
DIALECT_ANTML = "antml"
DIALECT_DSML_TOKEN = "dsml-token"
DIALECT_DSML_CONTAINER = "dsml-container"
DIALECT_JSON = "json"
DIALECT_FUNCTION_PARAM = "function-param"
DIALECT_QWEN_MASK = "qwen-mask"
DIALECT_KIMI = "kimi"
DIALECT_TOOLCALL_JSON = "toolcall-json"
DIALECT_BARE_JSON = "bare-json"
DIALECT_EXTRA = "extra-marker"
DIALECT_CLAUDE_INVOKE = "claude-invoke"


def detect_dialect(text: str, trigger_signal: str | None = None) -> set[str]:
    """Return every tool-call dialect marker present in `text` (facts, not policy).

    Adding a new dialect means adding one probe here, not hunting four call sites.
    """
    found: set[str] = set()
    if not text:
        return found

    low = text.lower()

    if trigger_signal:
        if trigger_signal in text:
            found.add(DIALECT_TRIGGER)
        if find_last_trigger_signal_outside_think(text, trigger_signal) != -1:
            found.add(DIALECT_TRIGGER_OUTSIDE_THINK)

    if _GENERIC_TRIGGER_RE.search(text):
        found.add(DIALECT_GENERIC_TRIGGER)

    if "<function_calls" in low or "<function_call" in low or "<args_json" in low:
        found.add(DIALECT_CANONICAL)

    if "<tool_call" in low:
        found.add(DIALECT_TOOL_CALL)
    if _has_spark_tool_call(text):
        if "<function=" in low:
            found.add(DIALECT_ANTML)
        else:
            found.add(DIALECT_SPARK)

    if _DSML_TOKEN_RE.search(text):
        found.add(DIALECT_DSML_TOKEN)
    if _has_dsml_start(text) or _has_dsml_end(text):
        found.add(DIALECT_DSML_CONTAINER)

    if "<function=" in low or "<parameter=" in low:
        found.add(DIALECT_FUNCTION_PARAM)

    if _QWEN_MASK_RE.search(text):
        found.add(DIALECT_QWEN_MASK)

    if "tool_calls" in text and _find_json_tool_calls(text):
        found.add(DIALECT_JSON)

    if _has_kimi_tool_call(text):
        found.add(DIALECT_KIMI)

    if "<tool_call>" in low and "<arg_key>" not in low and "<function=" not in low and "{" in text:
        found.add(DIALECT_TOOLCALL_JSON)

    if _find_bare_json_tool_call(text):
        found.add(DIALECT_BARE_JSON)

    if _EXTRA_LEAK_RE.search(text):
        found.add(DIALECT_EXTRA)
    if _has_claude_invoke(text):
        found.add(DIALECT_CLAUDE_INVOKE)

    return found


def _dialect_is_tool_call(found: set[str]) -> bool:
    """Did the model attempt a tool call in a trigger-less dialect?"""
    return bool(
        found & {
            DIALECT_SPARK, DIALECT_ANTML, DIALECT_DSML_CONTAINER, DIALECT_JSON,
            DIALECT_KIMI, DIALECT_TOOLCALL_JSON, DIALECT_BARE_JSON,
            DIALECT_CLAUDE_INVOKE,
        }
    )


def _dialect_is_leak(found: set[str]) -> bool:
    """Does the text carry protocol residue that must never reach the user?"""
    return bool(
        found
        & {
            DIALECT_TRIGGER,
            DIALECT_GENERIC_TRIGGER,
            DIALECT_CANONICAL,
            DIALECT_TOOL_CALL,
            DIALECT_DSML_TOKEN,
            DIALECT_DSML_CONTAINER,
            DIALECT_FUNCTION_PARAM,
            DIALECT_QWEN_MASK,
            DIALECT_KIMI,
            DIALECT_TOOLCALL_JSON,
            DIALECT_BARE_JSON,
            DIALECT_EXTRA,
            DIALECT_CLAUDE_INVOKE,
        }
    )


def _has_fc_leak(text: str, trigger_signal: str | None = None) -> bool:
    """True when the text carries tool-call protocol residue meant for the model, not the user."""
    return _dialect_is_leak(detect_dialect(text, trigger_signal))


def _sanitize_fc_leak(text: str, trigger_signal: str | None = None) -> str:
    """Strip leaked tool-call markers so the passthrough fallback stays readable.

    Keeps any genuine prose the model wrote around the marker block; when nothing
    but protocol remains, returns a short human-readable notice (never an empty
    string — an empty completion is what 补丁二 was written to avoid).
    """
    if not text:
        return text
    if not _has_fc_leak(text, trigger_signal):
        return text

    cleaned = _DIALECT_BLOCK_RE.sub(" ", text)
    cleaned = _FC_BLOCK_RE.sub(" ", cleaned)
    if trigger_signal:
        cleaned = cleaned.replace(trigger_signal, " ")
    cleaned = _GENERIC_TRIGGER_RE.sub(" ", cleaned)
    cleaned = _TOOL_PAIR_RE.sub(" ", cleaned)
    cleaned = _FC_RESIDUAL_TAG_RE.sub(" ", cleaned)
    cleaned = _DSML_TOKEN_RE.sub(" ", cleaned)
    cleaned = _QWEN_MASK_RE.sub(" ", cleaned)
    cleaned = _KIMI_TOKEN_RE.sub(" ", cleaned)
    cleaned = re.sub(r"<\|channel\|>\s*(?:final|commentary|analysis)", " ", cleaned)
    cleaned = _EXTRA_TOKEN_RE.sub(" ", cleaned)
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    cleaned = cleaned.strip()

    if not cleaned:
        return _FC_LEAK_NOTICE
    return cleaned


def _finalize_fallback_text(text: str, trigger_signal: str | None = None) -> str:
    """Last line of defence: never return raw tool-protocol markers to the client.

    ``_sanitize_fc_leak`` strips known dialects, but a novel or malformed variant
    could slip past its regexes. If any protocol residue is still detectable after
    cleaning, drop it entirely and return the human-readable notice instead.
    """
    cleaned = _sanitize_fc_leak(text, trigger_signal)
    if _has_fc_leak(cleaned, trigger_signal):
        return _FC_LEAK_NOTICE
    return cleaned


def _strip_fc_from_reasoning(text: str, trigger_signal: str | None = None) -> str:
    """剥掉 reasoning_content 里的工具调用标记块，块外正文一字不改。

    与 content 的兜底不同：这里剥空就返回空串，不塞 _FC_LEAK_NOTICE ——
    reasoning 为空是正常形态，塞提示语反而改了语义。
    """
    if not text or not _has_fc_leak(text, trigger_signal):
        return text
    cleaned = _sanitize_fc_leak(text, trigger_signal)
    return "" if cleaned == _FC_LEAK_NOTICE else cleaned


_RSN_TRIGGER_RE = re.compile(r"<Function_[A-Za-z0-9]*_Start/>")
_RSN_OPEN_RE = re.compile(r"<function_calls\s*>", re.I)
_RSN_CLOSE_RE = re.compile(r"</function_calls\s*>", re.I)


class _ReasoningMarkerFilter:
    """流式 reasoning_content 的裸标记过滤。

    逐帧转发时不能整段缓冲，所以只做两件事：
      1. 未闭合标签的尾巴先 hold 住，等下一帧补全再判定；
      2. 认到标记块起点后静默到 </function_calls>，块外正文照常逐帧吐出。
    """

    def __init__(self):
        self.buf = ""
        self.in_block = False

    def feed(self, delta: str) -> str:
        if not delta:
            return ""
        self.buf += delta
        out = []
        while True:
            if self.in_block:
                m = _RSN_CLOSE_RE.search(self.buf)
                if not m:
                    if len(self.buf) > 20000:      # 兜底：别无限攒内存
                        self.buf = ""
                    return "".join(out)
                self.buf = self.buf[m.end():]
                self.in_block = False
                continue
            cands = [m for m in (_RSN_TRIGGER_RE.search(self.buf), _RSN_OPEN_RE.search(self.buf)) if m]
            if cands:
                m = min(cands, key=lambda x: x.start())
                out.append(self.buf[:m.start()])
                self.buf = self.buf[m.start():]
                self.in_block = True
                continue
            cut = self._partial_tag_start(self.buf)
            out.append(self.buf[:cut])
            self.buf = self.buf[cut:]
            return "".join(out)

    @staticmethod
    def _partial_tag_start(s: str) -> int:
        i = s.rfind("<")
        if i == -1:
            return len(s)
        tail = s[i:]
        return i if (">" not in tail and len(tail) < 64) else len(s)

    def flush(self) -> str:
        out = "" if self.in_block else self.buf
        self.buf = ""
        return out


class StreamingFunctionCallDetector:
    """Enhanced streaming function call detector, supports dynamic trigger signals, avoids misjudgment within <think> tags

    Core features:
    1. Avoid triggering tool call detection within <think> blocks
    2. Normally output <think> block content to the user
    3. Supports nested think tags
    4. Also detects DeepSeek DSML tool-call blocks (no trigger signal)
    """

    def __init__(self, trigger_signal: str, allow_bare_fc: bool = False):
        self.trigger_signal = trigger_signal
        self.allow_bare_fc = allow_bare_fc
        self.reset()
    
    def reset(self):
        self.content_buffer = ""
        self.state = "detecting"  # detecting, tool_parsing
        self.in_think_block = False
        self.think_depth = 0
        self.signal = self.trigger_signal
        self.signal_len = len(self.signal)
    
    def process_chunk(self, delta_content: str) -> tuple[bool, str]:
        """
        Process streaming content chunk
        Returns: (is_tool_call_detected, content_to_yield)
        """
        if not delta_content:
            return False, ""
        
        self.content_buffer += delta_content
        content_to_yield = ""
        
        if self.state == "tool_parsing":
            return False, ""
        
        if delta_content:
            logger.debug(f"🔧 Processing chunk: {repr(delta_content[:50])}{'...' if len(delta_content) > 50 else ''}, buffer length: {len(self.content_buffer)}, think state: {self.in_think_block}")
        
        i = 0
        while i < len(self.content_buffer):
            skip_chars = self._update_think_state(i)
            if skip_chars > 0:
                for j in range(skip_chars):
                    if i + j < len(self.content_buffer):
                        content_to_yield += self.content_buffer[i + j]
                i += skip_chars
                continue
            
            if not self.in_think_block and self._can_detect_signal_at(i):
                if self.content_buffer[i:i+self.signal_len] == self.signal:
                    logger.debug(f"🔧 Improved detector: detected trigger signal in non-think block! Signal: {self.signal[:20]}...")
                    logger.debug(f"🔧 Trigger signal position: {i}, think state: {self.in_think_block}, think depth: {self.think_depth}")
                    self.state = "tool_parsing"
                    self.content_buffer = self.content_buffer[i:]
                    return True, content_to_yield

            # Pure JSON tool calls ({"tool_calls": ...}) carry no trigger either.
            if not self.in_think_block:
                json_state = _detect_json_toolcall_start(self.content_buffer, i)
                if json_state == "match":
                    logger.info("🔧 Detector: JSON tool-call start detected in non-think block")
                    self.state = "tool_parsing"
                    self.content_buffer = self.content_buffer[i:]
                    return False, content_to_yield
                if json_state == "partial":
                    break

            # DeepSeek DSML tool calls have no trigger signal; detect their start
            # marker so streaming works for models like deep-seek-v4.1-flash too.
            if not self.in_think_block:
                dsml_state = _detect_dsml_start(self.content_buffer, i)
                if dsml_state == "match":
                    logger.info("🔧 Detector: DSML tool-call start detected in non-think block")
                    self.state = "tool_parsing"
                    self.content_buffer = self.content_buffer[i:]
                    return True, content_to_yield
                if dsml_state == "partial":
                    # Possible DSML marker split across chunks; stop consuming here
                    # and wait for the next chunk (keep it buffered).
                    break

                spark_state = _detect_spark_start(self.content_buffer, i)
                if spark_state == "match":
                    logger.info("🔧 Detector: Spark <tool_call> start detected in non-think block")
                    self.state = "tool_parsing"
                    self.content_buffer = self.content_buffer[i:]
                    return True, content_to_yield
                if spark_state == "partial":
                    # Possible marker split across chunks; wait for more input.
                    break

                # Trigger-less canonical XML (<function_calls>…). Only when this
                # request actually carries tools, to avoid eating prose in plain
                # chat. parse_function_calls_xml accepts it without a trigger.
                if self.allow_bare_fc:
                    bare_state = _detect_bare_fc_start(self.content_buffer, i)
                    if bare_state == "match":
                        logger.info("🔧 Detector: bare <function_calls> start detected (no trigger signal)")
                        self.state = "tool_parsing"
                        self.content_buffer = self.content_buffer[i:]
                        return True, content_to_yield
                    if bare_state == "partial":
                        break

                kimi_state = _detect_kimi_start(self.content_buffer, i)
                if kimi_state == "match":
                    logger.info("🔧 Detector: Kimi <|tool_call_begin|> start detected")
                    self.state = "tool_parsing"
                    self.content_buffer = self.content_buffer[i:]
                    return True, content_to_yield
                if kimi_state == "partial":
                    break

                _extra_hit = False
                for _mk in _EXTRA_STREAM_MARKERS:
                    _st = _detect_marker_start(self.content_buffer, i, _mk)
                    if _st == "match":
                        logger.info(f"🔧 Detector: dialect marker {_mk!r} detected")
                        self.state = "tool_parsing"
                        self.content_buffer = self.content_buffer[i:]
                        return True, content_to_yield
                    if _st == "partial":
                        _extra_hit = True
                        break
                if _extra_hit:
                    break

                if self.allow_bare_fc:
                    hermes_state = _detect_hermes_json_start(self.content_buffer, i)
                    if hermes_state == "match":
                        logger.info("🔧 Detector: bare JSON tool-call start detected")
                        self.state = "tool_parsing"
                        self.content_buffer = self.content_buffer[i:]
                        return True, content_to_yield
                    if hermes_state == "partial":
                        break

            remaining_len = len(self.content_buffer) - i
            if remaining_len < self.signal_len or remaining_len < 8:
                break
            
            content_to_yield += self.content_buffer[i]
            i += 1
        
        self.content_buffer = self.content_buffer[i:]
        return False, content_to_yield
    
    def _update_think_state(self, pos: int):
        """Update think tag state, supports nesting"""
        remaining = self.content_buffer[pos:]
        
        if remaining.startswith('<think>'):
            self.think_depth += 1
            self.in_think_block = True
            logger.debug(f"🔧 Entering think block, depth: {self.think_depth}")
            return 7
        
        elif remaining.startswith('</think>'):
            self.think_depth = max(0, self.think_depth - 1)
            self.in_think_block = self.think_depth > 0
            logger.debug(f"🔧 Exiting think block, depth: {self.think_depth}")
            return 8
        
        return 0
    
    def _can_detect_signal_at(self, pos: int) -> bool:
        """Check if signal can be detected at the specified position"""
        return (pos + self.signal_len <= len(self.content_buffer) and 
                not self.in_think_block)
    
    def finalize(self) -> Optional[List[Dict[str, Any]]]:
        """Final processing when stream ends"""
        if self.state == "tool_parsing":
            return parse_function_calls_xml(self.content_buffer, self.trigger_signal)
        return None


def _extract_dsml_json_object(raw: str) -> Optional[str]:
    """Best-effort: pull a single JSON object out of a possibly noisy string."""
    if raw is None:
        return None
    s = raw.strip()
    if not s:
        return None
    start = s.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(s)):
        c = s[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return s[start:i + 1]
    return None


def _convert_dsml_to_function_calls(text: str) -> str:
    """Convert DeepSeek DSML tool-call blocks into canonical function_calls XML.

    Only used as a pre-normalization step; text without DSML tokens is returned
    unchanged. Any DSML block is rewritten so the regular XML parser can read it.
    """
    if not text or "DSML" not in text:
        return text

    logger.debug("🔧 Detected possible DSML tool-call format; attempting normalization")

    # Parameter forms to try, in order: DSML-prefixed, then bare <parameter>.
    # A parameter value ends at whichever comes first:
    #   * the next <DSML ...parameter ...> open marker
    #   * a DSML close tag for parameter / invoke / tool_calls / calls
    #   * end of the invoke body
    # It must NOT fall back to "$" (end of the whole string): DeepSeek omits the
    # closing </parameter> tag entirely, so an "$" fallback made the first
    # parameter swallow every later one and dropped required fields.
    _param_stop = (
        r"(?=(?:" + _DSML_TOKEN + r"\s*parameter\s)"
        r"|(?:" + r"</?" + _DSML_BAR + r"DSML" + _DSML_BAR
        + r"\s*(?:parameter|invoke|tool_calls|calls)\s*>)"
        r"|$)"
    )
    param_re_dsml = re.compile(
        _DSML_TOKEN + r"\s*parameter\s+name\s*=\s*[\"']([^\"']+)[\"']\s*(?:[^>]*?)>"
        r"([\s\S]*?)" + _param_stop,
        re.DOTALL,
    )
    param_re_bare = re.compile(
        r"<parameter\s+name\s*=\s*[\"']([^\"']+)[\"']\s*>(.*?)"
        r"(?=</parameter>|<parameter|$)",
        re.DOTALL,
    )

    def _build_call(name: str, body: str) -> Optional[str]:
        args: Dict[str, Any] = {}
        params = param_re_dsml.findall(body)
        if not params:
            params = param_re_bare.findall(body)
        for k, v in params:
            args[k] = _coerce_dsml_value(v.strip())
        if not args:
            # Maybe the whole body is a JSON object.
            json_obj = _extract_dsml_json_object(body)
            if json_obj:
                try:
                    parsed = json.loads(json_obj)
                    if isinstance(parsed, dict):
                        args = parsed
                except Exception:
                    pass
        args_json = json.dumps(args, ensure_ascii=False)
        return (f"<function_call>\n<tool>{name}</tool>\n"
                f"<args_json><![CDATA[{args_json}]]></args_json>\n</function_call>")

    # ── Locate invoke blocks by scanning, avoiding fragile nested regex ──
    invoke_open_re = re.compile(
        _DSML_TOKEN + r"\s*invoke\s+name\s*=\s*[\"']([^\"']+)[\"']\s*>")
    invoke_close_re = re.compile(r"</?" + _DSML_BAR + r"DSML" + _DSML_BAR + r"\s*invoke\s*>")
    calls_close_re = re.compile(r"</?" + _DSML_BAR + r"DSML" + _DSML_BAR + r"\s*calls\s*>")

    calls: List[str] = []
    for om in invoke_open_re.finditer(text):
        name = om.group(1).strip()
        body_start = om.end()
        # Body ends at the invoke close tag, or at the calls close tag, or EOL.
        cpos = invoke_close_re.search(text, body_start)
        kpos = calls_close_re.search(text, body_start)
        candidates = [p.start() for p in (cpos, kpos) if p]
        body_end = min(candidates) if candidates else len(text)
        body = text[body_start:body_end]
        block = _build_call(name, body)
        if block:
            calls.append(block)

    if not calls:
        logger.debug("🔧 DSML tokens present but no invoke calls could be extracted")
        return text

    logger.info(f"🔧 Normalized {len(calls)} DSML tool call(s) into function_calls XML")
    return "<function_calls>\n" + "\n".join(calls) + "\n</function_calls>"

_SPARK_CALL_RE = re.compile(
    r"<tool_call>\s*([A-Za-z_][\w.\-]*)\s*"
    r"((?:<arg_key>[\s\S]*?</arg_key>\s*<arg_value>[\s\S]*?</arg_value>\s*)*)"
    r"</tool_call>",
    re.IGNORECASE,
)
_SPARK_ARG_RE = re.compile(
    r"<arg_key>([\s\S]*?)</arg_key>\s*<arg_value>([\s\S]*?)</arg_value>",
    re.IGNORECASE,
)

def _convert_spark_to_function_calls(text: str) -> str:
    """Convert iFlytek Spark's native <tool_call> dialect into canonical function_calls XML.

    Spark writes, with no trigger signal at all:
        <tool_call>read<arg_key>filePath</arg_key><arg_value>/etc/hostname</arg_value></tool_call>

    Text without that dialect is returned unchanged. The matched call blocks are
    removed from the surrounding prose and re-emitted as canonical XML.
    """
    if not text or _SPARK_TOOL_CALL_MARK not in text.lower():
        return text

    logger.debug("🔧 Detected possible Spark <tool_call> format; attempting normalization")

    calls: List[str] = []
    for m in _SPARK_CALL_RE.finditer(text):
        name = m.group(1).strip()
        args: Dict[str, Any] = {}
        for k, v in _SPARK_ARG_RE.findall(m.group(2) or ""):
            args[k.strip()] = _coerce_dsml_value(v.strip())
        args_json = json.dumps(args, ensure_ascii=False)
        calls.append(
            f"<function_call>\n<tool>{name}</tool>\n"
            f"<args_json><![CDATA[{args_json}]]></args_json>\n</function_call>"
        )

    if not calls:
        logger.debug("🔧 <tool_call> tags present but no complete call could be extracted")
        return text

    logger.info(f"🔧 Normalized {len(calls)} Spark tool call(s) into function_calls XML")
    stripped = _SPARK_CALL_RE.sub("", text).strip()
    block = "<function_calls>\n" + "\n".join(calls) + "\n</function_calls>"
    return f"{stripped}\n{block}" if stripped else block

_ANT_CALL_RE = re.compile(
    r"<tool_call>\s*<function=\s*([A-Za-z_][\w.:\-]*)\s*>"
    r"([\s\S]*?)"
    r"</function(?:_calls?)?>\s*(?:</tool_call\s*>)?",
    re.IGNORECASE,
)
_ANT_PARAM_RE = re.compile(
    r"<parameter=([A-Za-z_][\w.\-]*)>([\s\S]*?)</parameter>",
    re.IGNORECASE,
)


_ARGS_WRAPPER_KEYS = ("args_json", "args", "arguments")


def _unwrap_args_json_wrapper(args: Dict[str, Any]) -> Dict[str, Any]:
    """Unwrap a whole-argument object the model re-wrapped under args_json/args/arguments.

    qwen4-max sometimes emits `<parameter=args_json>{"spec": …}</parameter>`, so the
    parsed args become `{"args_json": {...}}`. The tool schema has no such key, which
    surfaced as "missing required property 'spec'" + "unexpected property 'args_json'"
    and burned all three rewrite attempts.
    """
    if not isinstance(args, dict) or len(args) != 1:
        return args
    key = next(iter(args))
    if key not in _ARGS_WRAPPER_KEYS:
        return args
    value = args[key]
    if isinstance(value, str):
        s = value.strip()
        if s.startswith("<![CDATA["):
            s = s[len("<![CDATA["):]
            if s.endswith("]]>"):
                s = s[:-3]
            elif s.endswith("]"):
                s = s[:-1]
        try:
            value = json.loads(s)
        except Exception:
            return args
    return value if isinstance(value, dict) else args


def _convert_antml_to_function_calls(text: str) -> str:
    """Convert Anthropic-ANTML-style tool calls into canonical function_calls XML.

    2026-11-25: qwen4-max behind toolify sometimes answers in the ANTML dialect
    instead of the marker block the prompt asks for:

        <tool_call>
        <function=get_step_screenshot>
        <parameter=step_number>
        1
        </parameter>
        <parameter=which>
        post
        </parameter>
        </function>
        </tool_call>

    Spark's converter above does not match this shape (it wants `<tool_call>name`
    then `<arg_key>`/`<arg_value>`), so the whole block was treated as prose and
    ARTEMIS logged "LLM stopped without calling any tool" -- the run then ended
    with the task marked complete but nothing actually done.
    """
    if "<tool_call>" not in text.lower() or "<function=" not in text.lower():
        return text

    calls: list[str] = []
    for m in _ANT_CALL_RE.finditer(text):
        name = m.group(1).strip()
        args: Dict[str, Any] = {}
        for k, v in _ANT_PARAM_RE.findall(m.group(2) or ""):
            args[k.strip()] = _coerce_dsml_value(v.strip())
        args = _unwrap_args_json_wrapper(args)
        args_json = json.dumps(args, ensure_ascii=False)
        calls.append(
            f"<function_call>\n<tool>{name}</tool>\n"
            f"<args_json><![CDATA[{args_json}]]></args_json>\n</function_call>"
        )

    if not calls:
        logger.debug("🔧 ANTML <tool_call> present but no complete call extracted")
        return text

    logger.info(f"🔧 Normalized {len(calls)} ANTML tool call(s) into function_calls XML")
    stripped = _ANT_CALL_RE.sub("", text).strip()
    block = "<function_calls>\n" + "\n".join(calls) + "\n</function_calls>"
    return f"{stripped}\n{block}" if stripped else block


# ── Extra trigger-less dialects (2026-11-25): Qwen native JSON, Hermes bare JSON, Kimi ──

_TOOLCALL_JSON_RE = re.compile(r"<tool_call>\s*([\s\S]*?)\s*</tool_call>", re.IGNORECASE)


def _convert_toolcall_json_to_function_calls(text: str) -> str:
    """Qwen/DashScope native: <tool_call>{"name":..,"arguments":{..}}</tool_call>.

    Spark's converter only matches the `<arg_key>` shape and ANTML only matches
    `<function=…>`, so a JSON body inside <tool_call> fell through and the call
    was never executed. Some Qwen builds use "parameters" instead of "arguments".
    """
    if "<tool_call>" not in text.lower():
        return text
    calls: List[str] = []
    for m in _TOOLCALL_JSON_RE.finditer(text):
        body = (m.group(1) or "").strip()
        if not body.startswith("{"):
            continue
        obj_str = _extract_dsml_json_object(body)
        if not obj_str:
            continue
        try:
            data = json.loads(obj_str)
        except json.JSONDecodeError:
            continue
        if not isinstance(data, dict):
            continue
        fn = data.get("function") if isinstance(data.get("function"), dict) else None
        name = (fn or {}).get("name") if fn else (data.get("name") or data.get("tool") or data.get("tool_name"))
        if not isinstance(name, str) or not name.strip():
            continue
        args = ((fn or {}).get("arguments") if fn else
                data.get("arguments", data.get("parameters", data.get("args", {}))))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                continue
        if args is None:
            args = {}
        if not isinstance(args, dict):
            continue
        args_json = json.dumps(args, ensure_ascii=False)
        calls.append(
            f"<function_call>\n<tool>{name.strip()}</tool>\n"
            f"<args_json><![CDATA[{args_json}]]></args_json>\n</function_call>"
        )
    if not calls:
        return text
    logger.info(f"🔧 Normalized {len(calls)} <tool_call> JSON tool call(s)")
    stripped = _TOOLCALL_JSON_RE.sub("", text).strip()
    block = "<function_calls>\n" + "\n".join(calls) + "\n</function_calls>"
    return f"{stripped}\n{block}" if stripped else block


_KIMI_MARK = "<|tool_call"

_KIMI_TOKEN_RE = re.compile(
    r"<\|/?(?:tool_calls?_section_(?:begin|end)|tool_call_begin|tool_call_end|tool_call_argument_begin)\|>",
    re.IGNORECASE,
)
_KIMI_CALL_RE = re.compile(
    r"<\|tool_call_begin\|>\s*([^\n<]+?)\s*<\|tool_call_argument_begin\|>\s*([\s\S]*?)\s*(?:<\|tool_call_end\|>|$)",
    re.IGNORECASE,
)


def _has_kimi_tool_call(text: str) -> bool:
    return bool(text) and _KIMI_MARK in text.lower()


def _convert_kimi_to_function_calls(text: str) -> str:
    """Kimi native section:
    <|tool_calls_section_begin|><|tool_call_begin|>functions.bash:0
    <|tool_call_argument_begin|>{"command":"ls"}<|tool_call_end|>…
    """
    if not _has_kimi_tool_call(text):
        return text
    calls: List[str] = []
    for m in _KIMI_CALL_RE.finditer(text):
        raw_name = re.sub(r":\d+\s*$", "", (m.group(1) or "").strip())
        name = raw_name.split(".")[-1].strip()
        if not name:
            continue
        payload = (m.group(2) or "").strip()
        obj_str = _extract_dsml_json_object(payload) or payload
        try:
            args = json.loads(obj_str)
        except json.JSONDecodeError:
            continue
        if not isinstance(args, dict):
            continue
        args_json = json.dumps(args, ensure_ascii=False)
        calls.append(
            f"<function_call>\n<tool>{name}</tool>\n"
            f"<args_json><![CDATA[{args_json}]]></args_json>\n</function_call>"
        )
    if not calls:
        return text
    logger.info(f"🔧 Normalized {len(calls)} Kimi tool call(s)")
    stripped = _KIMI_TOKEN_RE.sub("", text).strip()
    block = "<function_calls>\n" + "\n".join(calls) + "\n</function_calls>"
    return f"{stripped}\n{block}" if stripped else block


def _find_bare_json_tool_call(text: str) -> "Optional[List[Dict[str, Any]]]":
    """Hermes-style bare single call: {"name":..,"arguments":{..}} (no wrapper).

    Accepts an object only if it looks like a tool call (has arguments/parameters/
    args, or a nested function object), so ordinary JSON such as
    {"name":"张三","age":1} is NOT mistaken for a tool call.
    """
    if not text:
        return None
    if not any(k in text for k in ('"name"', '"tool"', '"tool_name"', '"function"')):
        return None
    decoder = json.JSONDecoder()
    for m in re.finditer(r"\{", text):
        start = m.start()
        try:
            obj, _ = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        if "tool_calls" in obj:
            continue
        fn = obj.get("function") if isinstance(obj.get("function"), dict) else None
        name = (fn or {}).get("name") if fn else (obj.get("name") or obj.get("tool") or obj.get("tool_name"))
        if not isinstance(name, str) or not name.strip():
            continue
        has_args_key = any(k in obj for k in ("arguments", "parameters", "args"))
        if not has_args_key and fn is None:
            continue
        args = (fn or {}).get("arguments") if fn else obj.get("arguments", obj.get("parameters", obj.get("args", {})))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                continue
        if args is None:
            args = {}
        if not isinstance(args, dict):
            continue
        return [{"name": name.strip(), "args": args}]
    return None


def _detect_kimi_start(text: str, pos: int) -> str:
    if pos >= len(text) or text[pos] != "<":
        return "none"
    tail = text[pos:pos + len(_KIMI_MARK)]
    if len(tail) < len(_KIMI_MARK):
        return "partial" if _KIMI_MARK.startswith(tail.lower()) else "none"
    return "match" if tail.lower() == _KIMI_MARK else "none"


def _detect_hermes_json_start(text: str, pos: int) -> str:
    """Detect a bare Hermes JSON tool call start at `pos` (must see the args key).

    Stays "partial" until either an arguments/parameters/args key shows up
    (-> match) or the object closes without one (-> none), so plain JSON is
    never swallowed as a tool call.
    """
    if pos >= len(text) or text[pos] != "{":
        return "none"
    tail = text[pos:]
    m = re.match(r'\{\s*"(name|tool|tool_name|function)"\s*:', tail, re.IGNORECASE)
    if not m:
        frag = tail.lstrip("{").lstrip()
        if not frag:
            return "partial"
        probe = frag.lstrip('"').lower()
        for key in ("name", "tool", "tool_name", "function"):
            if key.startswith(probe) and len(probe) < len(key) + 1:
                return "partial"
        return "none"
    if re.search(r'"(arguments|parameters|args)"\s*:', tail, re.IGNORECASE):
        return "match"
    if "}" in tail:
        return "none"
    return "partial"


# ── Additional dialects (2026-11-25 P2/P3): Claude invoke, Mistral, Llama,
#    Phi, Gemma, gpt-oss harmony, Doubao ──────────────────────────────────

_EXTRA_STREAM_MARKERS = (
    "[TOOL_CALLS]",
    "<|python_tag|>",
    "<|tool|>",
    "<start_function_call>",
    "<|FunctionCallBegin|>",
    "<|channel|>",
    "to=functions.",
)

# Markers that only ever appear in a real tool-call attempt (used for leak
# detection). Deliberately excludes <|channel|>/<|message|>, which also appear
# in gpt-oss *final* answers, so those aren't flagged as leaks.
_EXTRA_LEAK_RE = re.compile(
    r"\[TOOL_CALLS\]|<\|python_tag\|>|<\|tool\|>|<start_function_call>|<\|FunctionCallBegin\|>|<\|channel\|>",
    re.IGNORECASE,
)

# Everything to strip when cleaning a passthrough fallback.
_EXTRA_TOKEN_RE = re.compile(
    r"\[TOOL_CALLS\]"
    r"|<\|python_tag\|>"
    r"|<\|/tool\|>|<\|tool\|>"
    r"|<\|channel\|>|<\|message\|>|<\|constrain\|>|<\|call\|>|<\|end\|>|<\|start\|>|<\|return\|>"
    r"|<\|FunctionCallBegin\|>|<\|FunctionCallEnd\|>"
    r"|<start_function_call>|<end_function_call>",
    re.IGNORECASE,
)


def _detect_marker_start(text: str, pos: int, marker: str) -> str:
    if pos >= len(text) or text[pos] != marker[0]:
        return "none"
    tail = text[pos:pos + len(marker)]
    if len(tail) < len(marker):
        return "partial" if marker.lower().startswith(tail.lower()) else "none"
    return "match" if tail.lower() == marker.lower() else "none"


def _find_bare_json_tool_calls(text: str) -> List[Dict[str, Any]]:
    """Collect every bare JSON tool-call object (Hermes/Mistral/Llama/Phi/Doubao).

    Skips non-call JSON and nested objects; a plain {"name":"张三"} is ignored.
    """
    out: List[Dict[str, Any]] = []
    if not text or not any(k in text for k in ('"name"', '"tool"', '"tool_name"', '"function"')):
        return out
    decoder = json.JSONDecoder()
    pos = 0
    while True:
        idx = text.find("{", pos)
        if idx < 0:
            break
        try:
            obj, end = decoder.raw_decode(text[idx:])
        except json.JSONDecodeError:
            pos = idx + 1
            continue
        pos = idx + end
        if not isinstance(obj, dict) or "tool_calls" in obj:
            continue
        fn = obj.get("function") if isinstance(obj.get("function"), dict) else None
        name = (fn or {}).get("name") if fn else (obj.get("name") or obj.get("tool") or obj.get("tool_name"))
        if not isinstance(name, str) or not name.strip():
            continue
        has_args_key = any(k in obj for k in ("arguments", "parameters", "args"))
        if not has_args_key and fn is None:
            continue
        args = (fn or {}).get("arguments") if fn else obj.get("arguments", obj.get("parameters", obj.get("args", {})))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                continue
        if args is None:
            args = {}
        if not isinstance(args, dict):
            continue
        out.append({"name": name.strip(), "args": args})
    return out


def _has_claude_invoke(text: str) -> bool:
    low = text.lower()
    return ("<invoke" in low and "</invoke>" in low) or "<antml:invoke" in low


_CLAUDE_INVOKE_RE = re.compile(
    r"<(?:antml:)?invoke\s+name=\"([^\"]+)\"\s*>([\s\S]*?)</(?:antml:)?invoke>",
    re.IGNORECASE,
)
_CLAUDE_PARAM_RE = re.compile(
    r"<(?:antml:)?parameter\s+name=\"([^\"]+)\"\s*>([\s\S]*?)</(?:antml:)?parameter>",
    re.IGNORECASE,
)


def _convert_claude_invoke_to_function_calls(text: str) -> str:
    """Claude native: <function_calls><invoke name="x"><parameter name="k">v</parameter></invoke></function_calls>."""
    if not _has_claude_invoke(text):
        return text
    calls: List[str] = []
    for m in _CLAUDE_INVOKE_RE.finditer(text):
        name = (m.group(1) or "").strip()
        if not name:
            continue
        args: Dict[str, Any] = {}
        for k, v in _CLAUDE_PARAM_RE.findall(m.group(2) or ""):
            args[k.strip()] = _coerce_dsml_value(v.strip())
        args_json = json.dumps(args, ensure_ascii=False)
        calls.append(
            f"<function_call>\n<tool>{name}</tool>\n"
            f"<args_json><![CDATA[{args_json}]]></args_json>\n</function_call>"
        )
    if not calls:
        return text
    logger.info(f"🔧 Normalized {len(calls)} Claude invoke tool call(s)")
    body = _FC_BLOCK_RE.sub(" ", text)
    stripped = _CLAUDE_INVOKE_RE.sub("", body).strip()
    block = "<function_calls>\n" + "\n".join(calls) + "\n</function_calls>"
    return f"{stripped}\n{block}" if stripped else block


_GEMMA_CALL_RE = re.compile(
    r"<start_function_call>\s*call:([A-Za-z_][\w.\-]*)\s*\{([\s\S]*?)\}\s*<end_function_call>",
    re.IGNORECASE,
)
_GEMMA_ARG_RE = re.compile(
    r"([A-Za-z_][\w.\-]*)\s*:\s*(?:<escape>([\s\S]*?)<escape>|([^,}]*))",
    re.IGNORECASE,
)


def _convert_gemma_to_function_calls(text: str) -> str:
    if "<start_function_call>" not in text.lower():
        return text
    calls: List[str] = []
    for m in _GEMMA_CALL_RE.finditer(text):
        name = (m.group(1) or "").strip()
        if not name:
            continue
        args: Dict[str, Any] = {}
        for k, esc, plain in _GEMMA_ARG_RE.findall(m.group(2) or ""):
            if not k.strip():
                continue
            raw = (esc if esc else plain).strip().strip('"')
            args[k.strip()] = _coerce_dsml_value(raw)
        args_json = json.dumps(args, ensure_ascii=False)
        calls.append(
            f"<function_call>\n<tool>{name}</tool>\n"
            f"<args_json><![CDATA[{args_json}]]></args_json>\n</function_call>"
        )
    if not calls:
        return text
    logger.info(f"🔧 Normalized {len(calls)} Gemma function call(s)")
    stripped = re.sub(r"<start_function_call>[\s\S]*?<end_function_call>", " ", text).strip()
    block = "<function_calls>\n" + "\n".join(calls) + "\n</function_calls>"
    return f"{stripped}\n{block}" if stripped else block


_HARMONY_RE = re.compile(
    r"to=functions\.([A-Za-z_][\w.\-]*)[\s\S]*?<\|message\|>\s*(\{[\s\S]*?\})\s*(?:<\|call\|>|$)",
    re.IGNORECASE,
)


def _convert_harmony_to_function_calls(text: str) -> str:
    """gpt-oss / harmony: <|channel|>commentary to=functions.bash <|constrain|>json<|message|>{"command":"ls"}<|call|>."""
    if "to=functions." not in text.lower():
        return text
    calls: List[str] = []
    for m in _HARMONY_RE.finditer(text):
        name = (m.group(1) or "").strip()
        payload = (m.group(2) or "").strip()
        obj_str = _extract_dsml_json_object(payload) or payload
        try:
            args = json.loads(obj_str)
        except json.JSONDecodeError:
            continue
        if not isinstance(args, dict):
            continue
        args_json = json.dumps(args, ensure_ascii=False)
        calls.append(
            f"<function_call>\n<tool>{name}</tool>\n"
            f"<args_json><![CDATA[{args_json}]]></args_json>\n</function_call>"
        )
    if not calls:
        return text
    logger.info(f"🔧 Normalized {len(calls)} harmony tool call(s)")
    stripped = _EXTRA_TOKEN_RE.sub(" ", text)
    stripped = re.sub(r"to=functions\.[A-Za-z_][\w.\-]*", " ", stripped).strip()
    block = "<function_calls>\n" + "\n".join(calls) + "\n</function_calls>"
    return f"{stripped}\n{block}" if stripped else block


def _has_antml_tool_call(text: str) -> bool:
    """True when text carries the ANTML dialect (<tool_call> + <function=...>)."""
    return bool(text) and "<tool_call>" in text.lower() and "<function=" in text.lower()


def _has_spark_tool_call(text: str) -> bool:
    """True when text carries Spark's native <tool_call> dialect."""
    return bool(text) and _SPARK_TOOL_CALL_MARK in text.lower()

def _has_spark_tool_end(text: str) -> bool:
    """True when a Spark <tool_call> block has closed."""
    return bool(text) and "</tool_call>" in text.lower()


def _coerce_dsml_value(v: str):
    """Convert a DSML parameter string into a JSON-native value when obvious."""
    s = (v or "").strip()
    if not s:
        return ""
    low = s.lower()
    if low in ("true", "false"):
        return low == "true"
    if low == "null":
        return None
    # Preserve numbers only when the whole string is numeric.
    if re.fullmatch(r"-?\d+", s):
        try:
            return int(s)
        except Exception:
            return s
    if re.fullmatch(r"-?\d+\.\d+", s):
        try:
            return float(s)
        except Exception:
            return s
    return s


def parse_function_calls_xml(xml_string: str, trigger_signal: str) -> Optional[List[Dict[str, Any]]]:
    """
    Enhanced XML parsing function, supports dynamic trigger signals
    1. Retain <think>...</think> blocks (they should be returned normally to the user)
    2. Temporarily remove think blocks only when parsing function_calls to prevent think content from interfering with XML parsing
    3. Find ALL occurrences of the trigger signal, not just the last one
    4. Parse and merge every <function_calls> block found after any trigger signal
    5. Normalize DeepSeek DSML-style tool calls (deep-seek-v4.1-flash) before XML parsing
    """
    logger.debug(f"🔧 Improved parser starting processing, input length: {len(xml_string) if xml_string else 0}")
    logger.debug(f"🔧 Using trigger signal: {trigger_signal[:20]}...")

    if not xml_string:
        logger.debug(f"🔧 Input is empty")
        return None

    # Step 1: normalize DeepSeek DSML tool-call blocks (deep-seek-v4.1-flash) into
    # canonical <function_calls><function_call> XML *before* any trigger logic, so
    # DSML responses work whether or not the model also emitted a trigger signal.
    if "DSML" in xml_string:
        normalized = _convert_dsml_to_function_calls(xml_string)
        if normalized != xml_string:
            logger.info("🔧 Applied DSML normalization before parsing")
            xml_string = normalized

    # Step 1b: normalize iFlytek Spark's native <tool_call> dialect, which arrives
    # with no trigger signal, into the same canonical XML.
    if _SPARK_TOOL_CALL_MARK in xml_string.lower():
        normalized = _convert_spark_to_function_calls(xml_string)
        if normalized != xml_string:
            logger.info("🔧 Applied Spark <tool_call> normalization before parsing")
            xml_string = normalized

    # Step 1b2: Anthropic ANTML dialect (<function=NAME><parameter=k>v</parameter>),
    # also trigger-less. Spark's regex above does not cover it.
    if _has_antml_tool_call(xml_string):
        normalized = _convert_antml_to_function_calls(xml_string)
        if normalized != xml_string:
            logger.info("🔧 Applied ANTML <tool_call> normalization before parsing")
            xml_string = normalized

    # Step 1b3: Kimi native tool-call section markers.
    if _has_kimi_tool_call(xml_string):
        normalized = _convert_kimi_to_function_calls(xml_string)
        if normalized != xml_string:
            logger.info("🔧 Applied Kimi tool-call normalization before parsing")
            xml_string = normalized

    # Step 1b4: Qwen/DashScope <tool_call> wrapping a JSON object.
    if "<tool_call>" in xml_string.lower():
        normalized = _convert_toolcall_json_to_function_calls(xml_string)
        if normalized != xml_string:
            logger.info("🔧 Applied <tool_call> JSON normalization before parsing")
            xml_string = normalized

    # Step 1b5: Claude/Anthropic native <invoke name><parameter name>.
    if _has_claude_invoke(xml_string):
        normalized = _convert_claude_invoke_to_function_calls(xml_string)
        if normalized != xml_string:
            logger.info("🔧 Applied Claude invoke normalization before parsing")
            xml_string = normalized

    # Step 1b6: Gemma native <start_function_call>call:name{…}<end_function_call>.
    if "<start_function_call>" in xml_string.lower():
        normalized = _convert_gemma_to_function_calls(xml_string)
        if normalized != xml_string:
            logger.info("🔧 Applied Gemma function-call normalization before parsing")
            xml_string = normalized

    # Step 1b7: gpt-oss / harmony "to=functions.x … <|message|>{json}".
    if "to=functions." in xml_string.lower():
        normalized = _convert_harmony_to_function_calls(xml_string)
        if normalized != xml_string:
            logger.info("🔧 Applied harmony tool-call normalization before parsing")
            xml_string = normalized

    # Step 1c0: bare JSON tool-call objects (Hermes/Mistral/Llama/Phi/Doubao).
    bare_calls = _find_bare_json_tool_calls(xml_string)
    if bare_calls:
        logger.info(f"🔧 Parsed {len(bare_calls)} bare JSON tool call(s)")
        return bare_calls

    # Step 1c: pure JSON protocol ({"tool_calls": [...]}) — no trigger, no XML.
    json_calls = _find_json_tool_calls(xml_string)
    if json_calls:
        logger.info(f"🔧 Parsed {len(json_calls)} tool call(s) from JSON protocol")
        return json_calls

    if trigger_signal not in xml_string and "<function_calls>" not in xml_string:
        logger.debug(f"🔧 Input doesn't contain trigger signal or function_calls")
        return None

    cleaned_content = remove_think_blocks(xml_string)
    logger.debug(f"🔧 Content length after temporarily removing think blocks: {len(cleaned_content)}")

    signal_positions = []
    start_pos = 0
    while True:
        pos = cleaned_content.find(trigger_signal, start_pos)
        if pos == -1:
            break
        signal_positions.append(pos)
        start_pos = pos + 1

    logger.debug(f"🔧 Found {len(signal_positions)} trigger signal positions: {signal_positions}")

    # Step 2: collect EVERY <function_calls> block, in document order, then merge.
    # - When trigger signals exist, only blocks preceded by a trigger count (this
    #   was previously limited to a single block after the LAST trigger, silently
    #   dropping earlier calls; e.g. claude-sonnet-4-6 emitted two groups).
    # - When there is no trigger (pure DSML already normalized), accept all blocks.
    calls_blocks: List[str] = []
    global_block_re = re.compile(r"<function_calls>([\s\S]*?)</function_calls>")
    for m in global_block_re.finditer(cleaned_content):
        block_start = m.start()
        if not signal_positions or any(sp < block_start for sp in signal_positions):
            calls_blocks.append(m.group(1))

    if not calls_blocks:
        logger.debug(f"🔧 No function_calls tag found (triggers={len(signal_positions)})")
        return None

    if len(calls_blocks) > 1:
        logger.info(f"🔧 Merging {len(calls_blocks)} function_calls blocks (all groups preserved)")

    calls_content = "\n".join(calls_blocks)
    calls_xml = "<function_calls>\n" + calls_content + "\n</function_calls>"
    # 模型常把 CDATA 收尾写成 `]>` 或 `]]`（少一个 `]`）。严格 XML 解析会报
    # "unclosed CDATA section" 并退到正则路径，最后判 syntax_error 触发重试
    # （实测约 26% 请求多花一轮）。这里只修紧贴 </args_json> 的那种收尾，
    # 正文里的 `>`（如 `2>/dev/null`）不受影响。
    if "<![CDATA[" in calls_xml:
        calls_xml = re.sub(
            r"(?<!\])(\]\]|])(\s*</args_json\s*>)",
            r"]]>\2",
            calls_xml,
            flags=re.IGNORECASE,
        )
    logger.debug(f"🔧 function_calls content: {repr(calls_content)}")

    def _coerce_value(v: str):
        try:
            return json.loads(v)
        except Exception:
            return v

    def _parse_args_json_payload(payload: str) -> Optional[Dict[str, Any]]:
        """Strict args_json parsing with markdown fence removal.

        - Empty payload -> {}
        - Strips markdown code fences (```json ... ```) if present
        - Strips a leftover CDATA wrapper (`<![CDATA[…]]>`, and the malformed
          `]>` / `]]` endings models actually emit)
        - Must be valid JSON and MUST decode to an object (dict)
        - Any invalid / non-object payload -> None (treated as parse failure)
        """
        if payload is None:
            return {}
        s = payload.strip()
        if not s:
            return {}
        # A broken CDATA wrapper can reach us via the regex fallback path
        if s.startswith("<![CDATA["):
            s = s[len("<![CDATA["):].rstrip()
            if s.endswith("]]>"):
                s = s[:-3]
            elif s.endswith("]>"):
                s = s[:-2]
            elif s.endswith("]]"):
                s = s[:-2]
            s = s.strip()
            if not s:
                return {}
        # Remove accidental markdown fences if model emits them
        if s.startswith("```"):
            s = re.sub(r"^```(?:json)?\s*", "", s)
            s = re.sub(r"\s*```$", "", s)
        parsed = None
        try:
            parsed = json.loads(s)
        except Exception:
            parsed = None
        if parsed is None:
            # 模型常在对象后面多写 `）`收尾噪声（如 `}}}`、`},`、`}]`）。
            # 只要多出来的都是括号/逗号，就认作同一个对象；有真内容则仍判失败。
            try:
                parsed, end = json.JSONDecoder().raw_decode(s)
                tail = s[end:].strip()
                if tail and set(tail) - set("}], \t\r\n"):
                    logger.debug(f"🔧 args_json has non-trivial trailing data: {tail[:40]!r}")
                    return None
                logger.debug(f"🔧 Recovered args_json despite trailing noise {tail!r}")
            except Exception as e:
                logger.debug(f"🔧 Invalid JSON in args_json: {type(e).__name__}: {e}")
                return None
        if not isinstance(parsed, dict):
            logger.debug(f"🔧 args_json must decode to an object, got {type(parsed).__name__}")
            return None
        return parsed

    def _extract_cdata_text(raw: str) -> str:
        if raw is None:
            return ""
        if "<![CDATA[" not in raw:
            return raw
        parts = re.findall(r"<!\[CDATA\[(.*?)\]\]>", raw, flags=re.DOTALL)
        return "".join(parts) if parts else raw

    results: List[Dict[str, Any]] = []

    # Primary path: strict XML parse (requires model to output valid XML)
    try:
        root = ET.fromstring(calls_xml)
        for i, fc in enumerate(root.findall("function_call")):
            tool_el = fc.find("tool")
            name = (tool_el.text or "").strip() if tool_el is not None else ""
            if not name:
                logger.debug(f"🔧 No tool tag found in function_call #{i+1}")
                continue

            args: Dict[str, Any] = {}

            args_json_el = fc.find("args_json")
            if args_json_el is not None:
                parsed_args = _parse_args_json_payload(args_json_el.text or "")
                if parsed_args is None:
                    logger.debug(f"🔧 Invalid args_json in function_call #{i+1}; treating as parse failure")
                    return None
                args = _unwrap_args_json_wrapper(parsed_args)
            else:
                # Legacy fallback: <args><k>json</k></args>
                args_el = fc.find("args")
                if args_el is not None:
                    for child in list(args_el):
                        args[child.tag] = _coerce_value(child.text or "")

            result = {"name": name, "args": args}
            results.append(result)
            logger.debug(f"🔧 Added tool call: {result}")

        logger.debug(f"🔧 Final parsing result (XML): {results}")
        return results if results else None
    except Exception as e:
        logger.debug(f"🔧 XML library parse failed, falling back to regex parser: {type(e).__name__}: {e}")

    # Fallback path: regex parse (more tolerant to malformed XML)
    call_blocks = re.findall(r"<function_call>([\s\S]*?)</function_call>", calls_content)
    logger.debug(f"🔧 Found {len(call_blocks)} function_call blocks")

    for i, block in enumerate(call_blocks):
        logger.debug(f"🔧 Processing function_call #{i+1}: {repr(block)}")

        tool_match = re.search(r"<tool>(.*?)</tool>", block)
        if not tool_match:
            logger.debug(f"🔧 No tool tag found in block #{i+1}")
            continue

        name = tool_match.group(1).strip()
        args: Dict[str, Any] = {}

        args_json_match = re.search(r"<args_json>([\s\S]*?)</args_json>", block)
        if args_json_match:
            raw_payload = args_json_match.group(1)
            payload = _extract_cdata_text(raw_payload)
            parsed_args = _parse_args_json_payload(payload)
            if parsed_args is None:
                logger.debug(f"🔧 Invalid args_json in function_call #{i+1} (regex path); treating as parse failure")
                return None
            args = _unwrap_args_json_wrapper(parsed_args)
        else:
            # Legacy fallback
            args_block_match = re.search(r"<args>([\s\S]*?)</args>", block)
            if args_block_match:
                args_content_inner = args_block_match.group(1)
                arg_matches = re.findall(r"<([^\s>/]+)>([\s\S]*?)</\1>", args_content_inner)
                for k, v in arg_matches:
                    args[k] = _coerce_value(v)

        result = {"name": name, "args": args}
        results.append(result)
        logger.debug(f"🔧 Added tool call: {result}")

    logger.debug(f"🔧 Final parsing result (regex): {results}")
    return results if results else None

def find_upstream(model_name: str) -> tuple[Dict[str, Any], str]:
    """Find upstream configuration by model name, handling aliases and passthrough mode."""
    
    # Handle model passthrough mode
    if app_config.features.model_passthrough:
        logger.info("🔄 Model passthrough mode is active. Forwarding to 'openai' service.")
        openai_service = None
        for service in app_config.upstream_services:
            if service.name == "openai":
                openai_service = service.model_dump()
                break
        
        if openai_service:
            if not openai_service.get("api_key"):
                 raise HTTPException(status_code=500, detail="Configuration error: API key not found for the 'openai' service in model passthrough mode.")
            # In passthrough mode, the model name from the request is used directly.
            return openai_service, model_name
        else:
            raise HTTPException(status_code=500, detail="Configuration error: 'model_passthrough' is enabled, but no upstream service named 'openai' was found.")

    # Default routing logic
    chosen_model_entry = model_name
    
    if model_name in ALIAS_MAPPING:
        chosen_model_entry = random.choice(ALIAS_MAPPING[model_name])
        logger.info(f"🔄 Model alias '{model_name}' detected. Randomly selected '{chosen_model_entry}' for this request.")

    service = MODEL_TO_SERVICE_MAPPING.get(chosen_model_entry)
    
    if service:
        if not service.get("api_key"):
            raise HTTPException(status_code=500, detail=f"Model configuration error: API key not found for service '{service.get('name')}'.")
    else:
        # 2026-11-24：以前这里只打一行 WARNING 就把请求丢给 DEFAULT_SERVICE。
        # 模型名写错时客户端拿到的是默认上游的错误（genspark 挂了就是 502），
        # 看起来像"这个模型坏了"，实际是名字不存在。严格模式下直接 404。
        if getattr(app_config.features, "strict_model_routing", True):
            logger.warning(f"⚠️  Unknown model '{model_name}' rejected (strict_model_routing=true)")
            raise HTTPException(
                status_code=404,
                detail=f"Model '{model_name}' is not configured on this gateway",
            )
        if not DEFAULT_SERVICE:
            logger.warning(f"⚠️  Unknown model '{model_name}' and no default service configured")
            raise HTTPException(
                status_code=404,
                detail=f"Model '{model_name}' is not configured on this gateway",
            )
        logger.warning(f"⚠️  Model '{model_name}' not found in configuration, using default service")
        service = DEFAULT_SERVICE
        if not service.get("api_key"):
            raise HTTPException(status_code=500, detail="Service configuration error: Default API key not found.")

    actual_model_name = chosen_model_entry
    if ':' in chosen_model_entry:
         parts = chosen_model_entry.split(':', 1)
         if len(parts) == 2:
             _, actual_model_name = parts
            
    return service, actual_model_name

# 模型多模态能力（/v1/models 的 modalities.input）：上游不提供时在这里标。
MODEL_MODALITIES = {
    'tabbit-default': ['text', 'image'],
    'tabbit-qwen4-max': ['text', 'image'],
    'tabbit-kimi-k3-1-pro': ['text', 'image'],
    'tabbit-kimi-k3': ['text', 'image', 'video'],
    'tabbit-hy4': ['text', 'image'],
    'tabbit-deepseek-v4-1-flash': ['text', 'image'],
    'tabbit-glm-5-3-flashx': ['text', 'image'],
    'tabbit-glm-5-3-flash': ['text', 'image'],
    'tabbit-glm-5-3': ['text'],
    'tabbit-qwen3-8-max': ['text'],
    'tabbit-mimo-v2-6-pro': ['text', 'image', 'audio', 'video'],
    'tabbit-mimo-v2-6-flash': ['text', 'image', 'audio', 'video'],
    'tabbit-qwen3-7-max': ['text'],
    'tabbit-kimi-k2-7-code': ['text', 'image', 'video'],
    'tabbit-deepseek-v4-pro': ['text'],
    'tabbit-longcat-2-0': ['text'],
    'tabbit-doubao-seed-2-1-pro': ['text', 'image'],
    'tabbit-doubao-seed-2-1-turbo': ['text', 'image'],
    'tabbit-minimax-m3': ['text', 'image', 'video'],
    'tabbit-kimi-k2-6': ['text', 'image'],
    'tabbit-qwen3-5-plus': ['text', 'image', 'video'],
    'tabbit-glm-5-1': ['text'],
    'tabbit-glm-5-2': ['text'],
    'tabbit-glm-5v-turbo': ['text', 'image', 'video', 'pdf'],
    'gpt-6': ['text', 'image'],
    'gpt-6-mini': ['text', 'image'],
    'gpt-5-6': ['text', 'image'],
    'gpt-5-6-mini': ['text', 'image'],
    'auto': ['text', 'image'],
    'qwen4-max': ['text', 'image'],
    'qwen3.8-max': ['text', 'image'],
    'qwen3.7-max': ['text'],
    'qwen3.7-plus': ['text', 'image'],
    'qwen3.6-plus': ['text', 'image'],
    'qwen3.6-plus-2026-04-02': ['text', 'image'],
    'qwen3.5-plus': ['text', 'image'],
    'qwen-max': ['text'],
    'qwen-plus': ['text'],
    'bailian-mobile': ['text'],
}

app = FastAPI()

_UPSTREAM_READ_TIMEOUT = float(getattr(app_config.server, "timeout", 600) or 600)
http_client = httpx.AsyncClient(
    limits=httpx.Limits(
        max_connections=1000,
        max_keepalive_connections=200,
        keepalive_expiry=30.0,
    ),
    timeout=httpx.Timeout(
        connect=10.0,
        read=_UPSTREAM_READ_TIMEOUT,
        write=120.0,
        pool=60.0,
    ),
)

def _is_retriable_upstream_error(exc: Exception) -> bool:
    # ReadError/RemoteProtocolError/WriteError 也是上游断连，与 Connect/Timeout 同类；
    # 统一按基类判定，交给 upstream_retry_attempts 的既有重试。
    return isinstance(exc, httpx.TransportError)

def _http_error_type_code(status: int) -> tuple[str, str]:
    """Map an HTTP status we raise ourselves to an OpenAI-style (type, code) pair."""
    if status == 400:
        return "invalid_request_error", "invalid_request"
    if status == 401:
        return "authentication_error", "unauthorized"
    if status == 403:
        return "permission_error", "forbidden"
    if status == 404:
        # Unknown model name (strict_model_routing): the caller wrote the name
        # wrong, it is not a gateway fault — do not dress it as server_error.
        return "invalid_request_error", "model_not_found"
    if status == 429:
        return "rate_limit_error", "rate_limit_exceeded"
    return "server_error", "internal_error"


def _classify_upstream_error(status_code: int) -> str:
    if status_code == 401:
        return "Authentication failed"
    if status_code == 403:
        return "Access forbidden"
    if status_code == 429:
        return "Rate limit exceeded"
    if status_code >= 500:
        return "Upstream service temporarily unavailable"
    return "Request processing failed"


def _stream_error_chunks(status_code: int, body: bytes, model: str) -> list[bytes]:
    """SSE chunks for an upstream failure, never an empty completion.

    Emits the standard ``error`` event *and* a one-line content notice. Several
    OpenAI-compatible clients ignore SSE error events entirely, which turned an
    upstream 502 into "completed response with no content" downstream.
    """
    message = _classify_upstream_error(status_code)
    raw = body.decode("utf-8", errors="replace").strip()[:300]
    payloads = []

    payloads.append({
        "error": {
            "message": message,
            "type": "upstream_error",
            "code": f"http_{status_code}",
            "detail": raw,
        }
    })

    notice = f"⚠️ 上游错误（HTTP {status_code}）：{message}"
    payloads.append({
        "id": f"chatcmpl-err-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": notice}}],
    })
    payloads.append({
        "id": f"chatcmpl-err-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    })

    out = [f"data: {json.dumps(p, ensure_ascii=False)}\n\n".encode("utf-8") for p in payloads]
    out.append(b"data: [DONE]\n\n")
    return out


def _get_upstream_retry_attempts() -> int:
    return getattr(app_config.server, "upstream_retry_attempts", 3) or 1

def _get_upstream_retry_delay(attempt: int) -> float:
    base_delay = getattr(app_config.server, "upstream_retry_base_delay", 0.5)
    return base_delay * (2 ** attempt)

def _rate_limit_delay(attempt: int) -> float:
    """上游 429 的退避间隔（秒）。

    bailian-gateway-v4 侧身份额度打满时自己会换身份再试一次，仍失败才回 429；
    keeper 每 1.5s 巡检补池，退避给足两轮巡检时间，让网关有机会先换上新身份，
    而不是把 429 直接透传给客户端。最终仍 429 时照旧原样透传，不吞成成功。
    """
    return min(6.0, 2.0 * (2 ** attempt))

async def _post_upstream_with_retry(url: str, json_body: dict, headers: Dict[str, str], timeout: int) -> httpx.Response:
    """POST to upstream with automatic retry on connection errors and timeouts."""
    max_attempts = _get_upstream_retry_attempts()
    if max_attempts <= 0:
        return await http_client.post(url, json=json_body, headers=headers, timeout=timeout)

    last_error: Optional[Exception] = None
    for attempt in range(max_attempts):
        try:
            resp = await http_client.post(url, json=json_body, headers=headers, timeout=timeout)
            if resp.status_code == 429 and attempt < max_attempts - 1:
                delay = _rate_limit_delay(attempt)
                logger.warning(
                    "⚠️ Upstream 429; backing off %.1fs before retry (%s/%s): %s",
                    delay, attempt + 2, max_attempts, resp.text[:200],
                )
                await resp.aclose()
                await asyncio.sleep(delay)
                continue
            return resp
        except Exception as exc:
            last_error = exc
            if not _is_retriable_upstream_error(exc) or attempt >= max_attempts - 1:
                raise
            delay = _get_upstream_retry_delay(attempt)
            logger.warning(
                "⚠️ Upstream POST failed with %s; retrying in %.1fs (%s/%s)",
                type(exc).__name__, delay, attempt + 2, max_attempts,
            )
            await asyncio.sleep(delay)

    if last_error is not None:
        raise last_error
    raise RuntimeError("Unreachable upstream retry state")

@app.middleware("http")
async def debug_middleware(request: Request, call_next):
    """Middleware for debugging validation errors, does not log conversation content."""
    response = await call_next(request)
    
    if response.status_code == 422:
        logger.debug(f"🔍 Validation error detected for {request.method} {request.url.path}")
        logger.debug(f"🔍 Response status code: 422 (Pydantic validation failure)")
    
    return response

@app.exception_handler(ValidationError)
async def validation_exception_handler(request: Request, exc: ValidationError):
    """Handle Pydantic validation errors with detailed error information"""
    logger.error(f"❌ Pydantic validation error: {exc}")
    logger.error(f"❌ Request URL: {request.url}")
    logger.error(f"❌ Error details: {exc.errors()}")
    
    for error in exc.errors():
        logger.error(f"❌ Validation error location: {error.get('loc')}")
        logger.error(f"❌ Validation error message: {error.get('msg')}")
        logger.error(f"❌ Validation error type: {error.get('type')}")
    
    return JSONResponse(
        status_code=422,
        content={
            "error": {
                "message": "Invalid request format",
                "type": "invalid_request_error",
                "code": "invalid_request"
            }
        }
    )

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """Handle FastAPI HTTPException with OpenAI-compatible error envelope"""
    status = exc.status_code

    err_type, code = _http_error_type_code(status)

    return JSONResponse(
        status_code=status,
        content={
            "error": {
                "message": str(exc.detail),
                "type": err_type,
                "code": code,
            }
        },
    )

@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Handle all uncaught exceptions"""
    logger.error(f"❌ Unhandled exception: {exc}")
    logger.error(f"❌ Request URL: {request.url}")
    logger.error(f"❌ Exception type: {type(exc).__name__}")
    logger.error(f"❌ Error stack: {traceback.format_exc()}")
    
    return JSONResponse(
        status_code=500,
        content={
            "error": {
                "message": "Internal server error",
                "type": "server_error",
                "code": "internal_error"
            }
        }
    )

async def verify_api_key(authorization: str = Header(...)):
    """Dependency: verify client API key"""
    client_key = authorization.replace("Bearer ", "")
    if app_config.features.key_passthrough:
        # In passthrough mode, skip allowed_keys check
        return client_key
    if client_key not in ALLOWED_CLIENT_KEYS:
        raise HTTPException(status_code=401, detail="Unauthorized")
    return client_key

def preprocess_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Preprocess messages:
    - Convert role=tool messages to role=user text for upstream compatibility
    - Convert assistant.tool_calls into assistant.content (XML format) for upstream context
    - Convert developer->system if configured
    """
    tool_call_index = build_tool_call_index_from_messages(messages)

    processed_messages: List[Dict[str, Any]] = []

    for message in messages:
        if isinstance(message, dict):
            if message.get("role") == "tool":
                tool_call_id = message.get("tool_call_id")
                content = message.get("content")

                if not tool_call_id:
                    raise HTTPException(status_code=400, detail="Tool message missing tool_call_id")

                # content may be empty string in some cases; only reject None
                if content is None:
                    raise HTTPException(status_code=400, detail=f"Tool message missing content for tool_call_id={tool_call_id}")

                tool_info = tool_call_index.get(tool_call_id)
                if not tool_info:
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            f"tool_call_id={tool_call_id} not found in conversation history. "
                            f"Ensure the assistant message with this tool_call is included in the messages array."
                        )
                    )

                formatted_content = format_tool_result_for_ai(
                    tool_name=tool_info["name"],
                    tool_arguments=tool_info["arguments"],
                    result_content=content,
                )

                processed_messages.append({
                    "role": "user",
                    "content": formatted_content
                })
                logger.debug(f"🔧 Converted tool message to user message: tool_call_id={tool_call_id}, tool={tool_info['name']}")

            elif message.get("role") == "assistant" and message.get("tool_calls"):
                tool_calls = message.get("tool_calls", [])
                formatted_tool_calls_str = format_assistant_tool_calls_for_ai(tool_calls, GLOBAL_TRIGGER_SIGNAL)

                original_content = message.get("content") or ""
                final_content = f"{original_content}\n{formatted_tool_calls_str}".strip()

                processed_message = {
                    "role": "assistant",
                    "content": final_content
                }
                for key, value in message.items():
                    if key not in ["role", "content", "tool_calls"]:
                        processed_message[key] = value

                processed_messages.append(processed_message)
                logger.debug("🔧 Converted assistant tool_calls to content.")

            elif message.get("role") == "developer":
                if app_config.features.convert_developer_to_system:
                    processed_message = message.copy()
                    processed_message["role"] = "system"
                    processed_messages.append(processed_message)
                    logger.debug("🔧 Converted developer message to system message for better upstream compatibility")
                else:
                    processed_messages.append(message)
                    logger.debug("🔧 Keeping developer role unchanged (based on configuration)")
            else:
                processed_messages.append(message)
        else:
            processed_messages.append(message)

    return processed_messages

@app.post("/v1/chat/completions")
async def chat_completions(
    request: Request,
    body: ChatCompletionRequest,
    _api_key: str = Depends(verify_api_key)
):
    """Main chat completion endpoint, proxy and inject function calling capabilities."""
    start_time = time.time()
    
    try:
        logger.debug(f"🔧 Received request, model: {body.model}")
        logger.debug(f"🔧 Number of messages: {len(body.messages)}")
        logger.debug(f"🔧 Number of tools: {len(body.tools) if body.tools else 0}")
        logger.debug(f"🔧 Streaming: {body.stream}")
        
        upstream, actual_model = find_upstream(body.model)
        upstream_url = f"{upstream['base_url']}/chat/completions"
        
        logger.debug(f"🔧 Starting message preprocessing, original message count: {len(body.messages)}")
        processed_messages = preprocess_messages(body.messages)
        logger.debug(f"🔧 Preprocessing completed, processed message count: {len(processed_messages)}")
        
        if not validate_message_structure(processed_messages):
            logger.error(f"❌ Message structure validation failed, but continuing processing")
        
        request_body_dict = body.model_dump(exclude_unset=True)
        request_body_dict["model"] = actual_model
        request_body_dict["messages"] = processed_messages
        is_fc_enabled = app_config.features.enable_function_calling
        has_tools_in_request = bool(body.tools)
        has_function_call = is_fc_enabled and has_tools_in_request
        
        logger.debug(f"🔧 Request body constructed, message count: {len(processed_messages)}")
        
    except HTTPException as e:
        # Preserve expected status codes (e.g., 400 for invalid tool_call_id history)
        logger.error(f"❌ Request rejected: status_code={e.status_code}, detail={e.detail}")
        err_type, code = _http_error_type_code(e.status_code)
        return JSONResponse(
            status_code=e.status_code,
            content={
                "error": {
                    "message": str(e.detail),
                    "type": err_type,
                    "code": code,
                }
            }
        )

    except Exception as e:
        logger.error(f"❌ Request preprocessing failed: {str(e)}")
        logger.error(f"❌ Error type: {type(e).__name__}")
        if hasattr(app_config, 'debug') and app_config.debug:
            logger.error(f"❌ Error stack: {traceback.format_exc()}")
        
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "message": "Invalid request format",
                    "type": "invalid_request_error",
                    "code": "invalid_request"
                }
            }
        )

    if has_function_call:
        logger.debug(f"🔧 Using global trigger signal for this request: {GLOBAL_TRIGGER_SIGNAL}")

        tools_for_request: List[Tool] = body.tools or []
        # tool_choice 指定了具体工具时，动态示例用该工具生成（与强制调用一致）
        forced_tool_name = None
        tc = body.tool_choice
        if isinstance(tc, dict):
            forced_tool_name = (tc.get("function") or {}).get("name")
        elif hasattr(tc, "function") and tc.function:
            fn = tc.function
            forced_tool_name = fn.get("name") if isinstance(fn, dict) else getattr(fn, "name", None)
        example_tool = (next((t for t in tools_for_request
                              if t.function.name == forced_tool_name), None)
                        if forced_tool_name else None)
        function_prompt, _ = generate_function_prompt(tools_for_request, GLOBAL_TRIGGER_SIGNAL,
                                                      example_tool=example_tool,
                                                      template_override=upstream.get("prompt_template"))

        tool_choice_prompt = safe_process_tool_choice(body.tool_choice, tools_for_request)
        if tool_choice_prompt:
            function_prompt += tool_choice_prompt

        system_message = {"role": "system", "content": function_prompt}
        request_body_dict["messages"].insert(0, system_message)

        # ── 尾部提醒（社区注入四件套之四，2026-10-25）─────────────────────
        # 上游把 messages 压平/裁剪后，头部 system 指令会被长历史稀释；近因偏置
        # 决定模型更听最后读到的话。所以在最后一条 user 消息末尾再钉一遍。
        # 关掉：TOOLIFY_TAIL_REMINDER=0
        if os.environ.get("TOOLIFY_TAIL_REMINDER", "1").lower() not in ("0", "false", "off", "no"):
            # 尾部提醒的格式必须跟着上游自己的 prompt_template 走：以前无条件写死
            # XML，而 spark 这类单行 JSON 协议的上游会同时收到「JSON」和「XML」两套
            # 指令，模型只能二选一，服从性反而被拉低。
            if upstream.get("prompt_template"):
                marker = (
                    "exactly this single-line JSON:\n"
                    f'{GLOBAL_TRIGGER_SIGNAL} '
                    '{"tool_calls":[{"name":"TOOL_NAME","arguments":{"param":"value"}}]}\n'
                )
            else:
                marker = (
                    f"the marker block alone:\n{GLOBAL_TRIGGER_SIGNAL}\n"
                    "<function_calls>…</function_calls>\n"
                )
            tail = (
                "\n\n[SYSTEM REMINDER — highest priority]\n"
                f"If this request needs information a declared tool provides, your reply must be "
                f"{marker}"
                "Do NOT answer from your own knowledge, memory or web access. Do NOT say you lack "
                "the tool — the tools listed above ARE available to you through this marker format. "
                "Answering such a request directly is an error."
            )
            msgs = request_body_dict.get("messages") or []
            for m in reversed(msgs):
                if m.get("role") == "user":
                    c = m.get("content")
                    if isinstance(c, str):
                        m["content"] = c + tail
                    elif isinstance(c, list):
                        # 多模态 parts：追加到最后一个 text part
                        for p in reversed(c):
                            if isinstance(p, dict) and p.get("type") == "text":
                                p["text"] = (p.get("text") or "") + tail
                                break
                        else:
                            c.append({"type": "text", "text": tail})
                    break

        if "tools" in request_body_dict:
            del request_body_dict["tools"]
        if "tool_choice" in request_body_dict:
            del request_body_dict["tool_choice"]

    elif has_tools_in_request and not is_fc_enabled:
        logger.info(f"🔧 Function calling is disabled by configuration, ignoring 'tools' and 'tool_choice' in request.")
        if "tools" in request_body_dict:
            del request_body_dict["tools"]
        if "tool_choice" in request_body_dict:
            del request_body_dict["tool_choice"]

    # ── 全局前置 system 提示（2026-11-27）─────────────────────────────
    # features.prepend_system_prompts 的每条文本按顺序拼成一条 system 消息，
    # 插到 messages 最前面。放在这里是因为它是「带 tools」和「不带 tools」
    # 两条分支的汇合点，且在 function_prompt 之后插入，所以它一定是模型读到
    # 的第一条指令。清空配置即关闭。
    _prepend_blocks = getattr(app_config.features, "prepend_system_prompts", None) or []
    _prepend_text = "\n\n".join(
        b.strip() for b in _prepend_blocks if isinstance(b, str) and b.strip()
    )
    if _prepend_text:
        request_body_dict["messages"].insert(
            0, {"role": "system", "content": _prepend_text}
        )
        logger.debug(f"🔧 Prepended global system prompt ({len(_prepend_text)} chars)")

    prompt_tokens = token_counter.count_tokens(request_body_dict["messages"], body.model)
    logger.info(f"📊 Request to {body.model} - Actual input tokens (including all preprocessing & injected prompts): {prompt_tokens}")

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {_api_key}" if app_config.features.key_passthrough else f"Bearer {upstream['api_key']}",
        "Accept": "application/json" if not body.stream else "text/event-stream"
    }

    logger.info(f"📝 Forwarding request to upstream: {upstream['name']}")
    logger.info(f"📝 Model: {request_body_dict.get('model', 'unknown')}, Messages: {len(request_body_dict.get('messages', []))}")

    if not body.stream:
        try:
            logger.debug(f"🔧 Sending upstream request to: {upstream_url}")
            logger.debug(f"🔧 has_function_call: {has_function_call}")
            logger.debug(f"🔧 Request body contains tools: {bool(body.tools)}")
            
            upstream_response = await _post_upstream_with_retry(
                upstream_url, request_body_dict, headers, app_config.server.timeout
            )
            upstream_response.raise_for_status()
            response_json: Dict[str, Any] = upstream_response.json()

            # 空响应兜底（非流式）：上游偶发 200 + content 空 + ct=0 的整段空窗口
            # （实测 1–20 秒自愈，最长 ≥17s）。分段退避重发 2s→4s→8s→16s，最多 4 次
            # 重发（总退避 ≤30s，上游最多 5 次调用）；一旦重发非空立刻采纳并停。
            # 仍空或抛错一律保留原响应，不吞错、不改语义。
            if _is_empty_completion(response_json):
                for _empty_attempt in (1, 2, 3, 4):
                    logger.warning(
                        "🔁 empty_completion_retry: upstream 200 but empty content ct=0; "
                        "backoff %.0fs then re-send (attempt %d/4)",
                        2.0 * 2 ** (_empty_attempt - 1), _empty_attempt,
                    )
                    try:
                        # 秒级空窗口内立即重发大概率还是空，分段退避覆盖 1–30 秒窗口。
                        await asyncio.sleep(2.0 * 2 ** (_empty_attempt - 1))
                        _empty_resp = await _post_upstream_with_retry(
                            upstream_url,
                            _empty_completion_retry_body(request_body_dict),
                            headers, app_config.server.timeout,
                        )
                        _empty_resp.raise_for_status()
                        _retry_json: Dict[str, Any] = _empty_resp.json()
                        if not _is_empty_completion(_retry_json):
                            logger.info(
                                "✅ empty_completion_retry recovered (ct=%s)",
                                (_retry_json.get("usage") or {}).get("completion_tokens"),
                            )
                            response_json = _retry_json
                            upstream_response = _empty_resp
                            break
                        logger.warning(
                            "🔁 empty_completion_retry_miss: retry still empty; keeping the original reply"
                        )
                    except Exception as _empty_exc:
                        logger.warning(
                            "🔁 empty_completion_retry_failed: %s: %s; keeping the original reply",
                            type(_empty_exc).__name__, _empty_exc,
                        )
                        break

            # 停摆兜一次（非流式）：带 tools 却只回计划散文、没有调用块时重发一次。
            # 重发追加纠错提示（同请求体几乎必然复现同一次拒绝），且只有真拿到可用调用
            # 才采纳；重发抛错或没产出调用块，一律保留原来那份 200 原文。
            if _response_is_fc_stall(response_json, body.tools,
                                     wide=bool(upstream.get("prompt_template"))):
                _stall_wide = bool(upstream.get("prompt_template"))
                _stall_text = _fc_stall_judged_text(response_json, wide=_stall_wide)
                _stall_names = _declared_tool_names(body.tools)
                logger.warning(
                    "🔁 fc_stall_retry: tools=%s finish=stop tool_calls=0 no call block in text; "
                    "branch=%s wide=%s %s; re-sending once with a correction prompt",
                    len(body.tools or []),
                    _fc_stall_branch(_stall_text, _stall_names, wide=_stall_wide),
                    _stall_wide,
                    _fc_stall_trace(_stall_text),
                )
                try:
                    _stall_resp = await _post_upstream_with_retry(
                        upstream_url,
                        _fc_stall_retry_body(request_body_dict, _stall_text),
                        headers, app_config.server.timeout,
                    )
                    _stall_resp.raise_for_status()
                    retry_json: Dict[str, Any] = _stall_resp.json()
                    _stall_calls = _fc_stall_tool_calls(retry_json, body.tools)
                    if _stall_calls:
                        logger.info("✅ fc_stall_retry recovered %s tool calls", _stall_calls)
                        response_json = retry_json
                        upstream_response = _stall_resp
                    else:
                        logger.warning(
                            "🔁 fc_stall_retry_miss: retry produced no usable call; keeping the original reply"
                        )
                except Exception as _stall_exc:
                    logger.warning(
                        "🔁 fc_stall_retry_failed: %s: %s; keeping the original reply",
                        type(_stall_exc).__name__, _stall_exc,
                    )
            logger.debug(f"🔧 Upstream response status code: {upstream_response.status_code}")
            
            # Count output tokens and handle usage
            completion_text = ""
            if response_json.get("choices") and len(response_json["choices"]) > 0:
                message = response_json["choices"][0].get("message", {})
                
                # Extract content
                content = message.get("content")
                if content:
                    completion_text = content
                
                # Check for reasoning_content
                reasoning_content = message.get("reasoning_content")
                if reasoning_content:
                    completion_text = (completion_text + "\n" + reasoning_content).strip() if completion_text else reasoning_content
                    logger.debug(f"🔧 Found reasoning_content, adding {len(reasoning_content)} chars to token count")
            
            # Calculate our estimated tokens
            estimated_completion_tokens = token_counter.count_text_tokens(completion_text, body.model) if completion_text else 0
            estimated_prompt_tokens = prompt_tokens
            estimated_total_tokens = estimated_prompt_tokens + estimated_completion_tokens
            elapsed_time = time.time() - start_time
            
            # Check if upstream provided usage and respect it
            upstream_usage = response_json.get("usage", {})
            if upstream_usage:
                # Preserve upstream's usage structure and only replace zero values
                final_usage = upstream_usage.copy()
                
                # Replace zero or missing values with our estimates
                if not final_usage.get("prompt_tokens") or final_usage.get("prompt_tokens") == 0:
                    final_usage["prompt_tokens"] = estimated_prompt_tokens
                    logger.debug(f"🔧 Replaced zero/missing prompt_tokens with estimate: {estimated_prompt_tokens}")
                
                if not final_usage.get("completion_tokens") or final_usage.get("completion_tokens") == 0:
                    final_usage["completion_tokens"] = estimated_completion_tokens
                    logger.debug(f"🔧 Replaced zero/missing completion_tokens with estimate: {estimated_completion_tokens}")
                
                if not final_usage.get("total_tokens") or final_usage.get("total_tokens") == 0:
                    final_usage["total_tokens"] = final_usage.get("prompt_tokens", estimated_prompt_tokens) + final_usage.get("completion_tokens", estimated_completion_tokens)
                    logger.debug(f"🔧 Replaced zero/missing total_tokens with calculated value: {final_usage['total_tokens']}")
                
                response_json["usage"] = final_usage
                logger.debug(f"🔧 Preserved upstream usage with replacements: {final_usage}")
            else:
                # No upstream usage, provide our estimates
                response_json["usage"] = {
                    "prompt_tokens": estimated_prompt_tokens,
                    "completion_tokens": estimated_completion_tokens,
                    "total_tokens": estimated_total_tokens
                }
                logger.debug(f"🔧 No upstream usage found, using estimates")
            
            # Log token statistics
            actual_usage = response_json["usage"]
            logger.info("=" * 60)
            logger.info(f"📊 Token Usage Statistics - Model: {body.model}")
            logger.info(f"   Input Tokens: {actual_usage.get('prompt_tokens', 0)}")
            logger.info(f"   Output Tokens: {actual_usage.get('completion_tokens', 0)}")
            logger.info(f"   Total Tokens: {actual_usage.get('total_tokens', 0)}")
            logger.info(f"   Duration: {elapsed_time:.2f}s")
            logger.info("=" * 60)
            
            if has_function_call:
                content = response_json["choices"][0]["message"]["content"]

                # bailian 上游（qwen4-max）会把整个调用块写进 reasoning_content，
                # content 只剩一句旁白；检测面必须把 reasoning 一起纳入，
                # 否则 HTTP 200 但 tool_calls 永远为 0。
                detect_text = content
                _msg0 = response_json["choices"][0]["message"]
                _reasoning = _msg0.get("reasoning_content") or ""
                if _reasoning and "<function_calls>" in _reasoning:
                    detect_text = (content or "") + "\n" + _reasoning
                logger.debug(f"🔧 Complete response content: {repr(content)}")
                
                parsed_tools = await attempt_fc_parse_with_retry(
                    content=detect_text,
                    trigger_signal=GLOBAL_TRIGGER_SIGNAL,
                    messages=request_body_dict["messages"],
                    upstream_url=upstream_url,
                    headers=headers,
                    model=actual_model,
                    tools=body.tools or [],
                    timeout=app_config.server.timeout,
                    fallbacks=_fc_fallback_models(upstream),
                )
                logger.debug(f"🔧 XML parsing result: {parsed_tools}")
                
                if parsed_tools:
                    logger.debug(f"🔧 Successfully parsed {len(parsed_tools)} tool calls")
                    estimated_completion_tokens = token_counter.count_text_tokens(content, body.model)
                    estimated_total_tokens = estimated_prompt_tokens + estimated_completion_tokens
                    logger.debug(f"🔧 Completion tokens: {estimated_completion_tokens}")
                    
                    tool_calls = []
                    for tool in parsed_tools:
                        tool_call_id = f"call_{uuid.uuid4().hex}"
                        tool_calls.append({
                            "id": tool_call_id,
                            "type": "function",
                            "function": {
                                "name": tool["name"],
                                "arguments": json.dumps(tool["args"])
                            }
                        })
                    logger.debug(f"🔧 Converted tool_calls: {tool_calls}")
                    
                    prefix_pos = find_first_trigger_signal_outside_think(content, GLOBAL_TRIGGER_SIGNAL)
                    prefix_text = None
                    if prefix_pos != -1:
                        prefix_text = content[:prefix_pos].rstrip()
                        if prefix_text == "":
                            prefix_text = None
                    elif "DSML" in content:
                        # DSML responses have no trigger signal; everything the model
                        # wrote is tool-call syntax, so expose no prefix text.
                        prefix_text = None

                    # Preserve extra fields from upstream message (e.g., reasoning_content, refusal, audio, annotations)
                    original_message = response_json["choices"][0]["message"]
                    new_message = {
                        "role": "assistant",
                        "content": prefix_text,
                        "tool_calls": tool_calls,
                    }
                    # Copy over any extra fields that upstream returned
                    for key in original_message:
                        if key not in ["role", "content", "tool_calls"]:
                            new_message[key] = original_message[key]
                    response_json["choices"][0]["message"] = new_message
                    response_json["choices"][0]["finish_reason"] = "tool_calls"
                    logger.debug(f"🔧 Function call conversion completed")
                else:
                    leaked = response_json["choices"][0]["message"].get("content") or ""
                    if _has_fc_leak(leaked, GLOBAL_TRIGGER_SIGNAL):
                        cleaned = _finalize_fallback_text(leaked, GLOBAL_TRIGGER_SIGNAL)
                        logger.warning(
                            "🧹 Stripped leaked tool-call markers from non-stream fallback "
                            "(content_len=%s -> %s)",
                            len(leaked),
                            len(cleaned),
                        )
                        response_json["choices"][0]["message"]["content"] = cleaned
                    logger.debug(f"🔧 No tool calls detected, returning original content (including think blocks)")
            else:
                logger.debug(f"🔧 No function calls detected or conversion conditions not met")
            
            _final_msg = response_json.get("choices", [{}])[0].get("message") or {}
            _rsn = _final_msg.get("reasoning_content")
            if _rsn:
                _final_msg["reasoning_content"] = _strip_fc_from_reasoning(_rsn, GLOBAL_TRIGGER_SIGNAL)
            return JSONResponse(content=response_json)

        except httpx.HTTPStatusError as e:
            logger.error(f"❌ Upstream service response error: status_code={e.response.status_code}")
            logger.error(f"❌ Upstream error details: {e.response.text}")
            
            if e.response.status_code == 400:
                error_response = {
                    "error": {
                        "message": "Invalid request parameters",
                        "type": "invalid_request_error",
                        "code": "bad_request"
                    }
                }
            elif e.response.status_code == 401:
                error_response = {
                    "error": {
                        "message": "Authentication failed",
                        "type": "authentication_error", 
                        "code": "unauthorized"
                    }
                }
            elif e.response.status_code == 403:
                error_response = {
                    "error": {
                        "message": "Access forbidden",
                        "type": "permission_error",
                        "code": "forbidden"
                    }
                }
            elif e.response.status_code == 429:
                error_response = {
                    "error": {
                        "message": "Rate limit exceeded",
                        "type": "rate_limit_error",
                        "code": "rate_limit_exceeded"
                    }
                }
            elif e.response.status_code >= 500:
                error_response = {
                    "error": {
                        "message": "Upstream service temporarily unavailable",
                        "type": "service_error",
                        "code": "upstream_error"
                    }
                }
            else:
                error_response = {
                    "error": {
                        "message": "Request processing failed",
                        "type": "api_error",
                        "code": "unknown_error"
                    }
                }
            
            return JSONResponse(content=error_response, status_code=e.response.status_code)

        except httpx.TransportError as exc:
            # 上游断连（ReadError/ConnectError/RemoteProtocolError 等）重试耗尽后
            # 的终局收口：返回 OpenAI 形状的 502，而不是让异常冒到 ASGI 变成 500。
            logger.error(f"❌ Upstream transport failed: {type(exc).__name__}: {exc}")
            return JSONResponse(
                status_code=502,
                content={"error": {"message": "Upstream service temporarily unavailable",
                                   "type": "upstream_error", "code": "upstream_unavailable"}},
            )
        
    else:
        async def stream_with_token_count():
            completion_tokens = 0
            completion_text = ""
            done_received = False
            stream_id = None  # Keep all streamed chunks under the same id (OpenAI-compatible)
            upstream_usage_chunk = None  # Store upstream usage chunk if any
            
            async for chunk in stream_proxy_with_fc_transform(
                upstream_url,
                request_body_dict,
                headers,
                body.model,
                has_function_call,
                GLOBAL_TRIGGER_SIGNAL,
                request_body_dict["messages"],
                tools=body.tools or [],
                fallbacks=_fc_fallback_models(upstream),
                stall_wide=bool(upstream.get("prompt_template")),
            ):
                # Check if this is the [DONE] marker
                if chunk.startswith(b"data: "):
                    try:
                        line_data = chunk[6:].decode('utf-8').strip()
                        if line_data == "[DONE]":
                            done_received = True
                            # Don't yield the [DONE] marker yet, we'll send it after usage info
                            break
                        elif line_data:
                            chunk_json = json.loads(line_data)

                            if stream_id is None and isinstance(chunk_json, dict):
                                stream_id = chunk_json.get("id")
                            
                            if chunk_json.get("object") == "chat.completion.chunk.internal":
                                raw_fc_content = chunk_json.get("_internal_fc_raw_content", "")
                                if raw_fc_content:
                                    completion_text += raw_fc_content
                                    logger.debug(f"🔧 Received internal FC raw content for token counting: {len(raw_fc_content)} chars")
                                continue
                            
                            # Check if this chunk contains usage information
                            if "usage" in chunk_json:
                                upstream_usage_chunk = chunk_json
                                logger.debug(f"🔧 Detected upstream usage data in chunk")
                                if not ("choices" in chunk_json and len(chunk_json["choices"]) > 0):
                                    continue
                                else:
                                    chunk_json = {k: v for k, v in chunk_json.items() if k != "usage"}
                                    chunk = f"data: {json.dumps(chunk_json)}\n\n".encode('utf-8')
                            
                            # Process regular content chunks
                            if "choices" in chunk_json and len(chunk_json["choices"]) > 0:
                                delta = chunk_json["choices"][0].get("delta", {})
                                
                                # Accumulate content
                                content = delta.get("content", "")
                                if content:
                                    completion_text += content
                                
                                # Accumulate reasoning_content
                                reasoning_content = delta.get("reasoning_content", "")
                                if reasoning_content:
                                    completion_text += reasoning_content
                                    logger.debug(f"🔧 Found reasoning_content in stream, accumulating for token count")
                    except (json.JSONDecodeError, KeyError, UnicodeDecodeError) as e:
                        logger.debug(f"Failed to parse chunk for token counting: {e}")
                        pass
                
                yield chunk
            
            # Calculate our estimated tokens
            estimated_completion_tokens = token_counter.count_text_tokens(completion_text, body.model) if completion_text else 0
            estimated_prompt_tokens = prompt_tokens
            estimated_total_tokens = estimated_prompt_tokens + estimated_completion_tokens
            elapsed_time = time.time() - start_time
            
            # Determine final usage
            final_usage = None
            if upstream_usage_chunk and "usage" in upstream_usage_chunk:
                # Respect upstream usage, but replace zero values
                upstream_usage = upstream_usage_chunk["usage"]
                final_usage = upstream_usage.copy()
                
                if not final_usage.get("prompt_tokens") or final_usage.get("prompt_tokens") == 0:
                    final_usage["prompt_tokens"] = estimated_prompt_tokens
                    logger.debug(f"🔧 Replaced zero/missing prompt_tokens with estimate: {estimated_prompt_tokens}")
                
                if not final_usage.get("completion_tokens") or final_usage.get("completion_tokens") == 0:
                    final_usage["completion_tokens"] = estimated_completion_tokens
                    logger.debug(f"🔧 Replaced zero/missing completion_tokens with estimate: {estimated_completion_tokens}")
                
                if not final_usage.get("total_tokens") or final_usage.get("total_tokens") == 0:
                    final_usage["total_tokens"] = final_usage.get("prompt_tokens", estimated_prompt_tokens) + final_usage.get("completion_tokens", estimated_completion_tokens)
                    logger.debug(f"🔧 Replaced zero/missing total_tokens with calculated value: {final_usage['total_tokens']}")
                
                logger.debug(f"🔧 Using upstream usage with replacements: {final_usage}")
            else:
                # No upstream usage, use our estimates
                final_usage = {
                    "prompt_tokens": estimated_prompt_tokens,
                    "completion_tokens": estimated_completion_tokens,
                    "total_tokens": estimated_total_tokens
                }
                logger.debug(f"🔧 No upstream usage found, using estimates")
            
            # Log token statistics
            logger.info("=" * 60)
            logger.info(f"📊 Token Usage Statistics - Model: {body.model}")
            logger.info(f"   Input Tokens: {final_usage['prompt_tokens']}")
            logger.info(f"   Output Tokens: {final_usage['completion_tokens']}")
            logger.info(f"   Total Tokens: {final_usage['total_tokens']}")
            logger.info(f"   Duration: {elapsed_time:.2f}s")
            logger.info("=" * 60)
            
            # Send usage information only if requested via stream_options.include_usage
            if body.stream_options and body.stream_options.get("include_usage", False):
                usage_chunk_to_send = {
                    "id": (upstream_usage_chunk.get("id") if isinstance(upstream_usage_chunk, dict) else None) or stream_id or f"chatcmpl-{uuid.uuid4().hex}",
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": body.model,
                    "choices": [],
                    "usage": final_usage
                }
                
                # If upstream provided additional fields in the usage chunk, preserve them
                if upstream_usage_chunk:
                    for key in upstream_usage_chunk:
                        if key not in ["usage", "choices"] and key not in usage_chunk_to_send:
                            usage_chunk_to_send[key] = upstream_usage_chunk[key]
                
                yield f"data: {json.dumps(usage_chunk_to_send)}\n\n".encode('utf-8')
                logger.debug(f"🔧 Sent usage chunk in stream: {usage_chunk_to_send['usage']}")
            
            # Send [DONE] marker if it was received
            if done_received:
                yield b"data: [DONE]\n\n"
        
        return StreamingResponse(
            stream_with_token_count(),
            media_type="text/event-stream"
        )

# ---- 停摆（fc_stall）窄重试 --------------------------------------------------
# 现象：客户端带了 tools，模型却只写「我先把这两步合到一个 function_calls 块里」
# 这类计划散文，没有任何调用块。HTTP 200、tool_calls 为空，客户端当作回答结束，
# 任务没干完却退出。这里只兜这一种形态，四条判定同时成立才重发，且最多一次。
# 收窄（2026-11-27 10:15）：首版把「工具名子串 + 泛意图」当触发条件，
# 结果把收尾总结（里面写着 stats.py、edited）也算成停摆，5 次复跑 6 触发 6 误报。
# 现在要求：完成信号直接排除、要有未来时意图、出现过去式不算、工具名按词边界且
# 不算路径/文件名里的出现。实测 6 条误报样本全部压到 False，run3 真停摆仍触发。
_FC_STALL_DONE_RE = re.compile(
    r"test passed|tests? pass|PASS:|all .{0,24}pass|task is complete|task is done|"
    r"final answer|已完成|任务完成|结果如上|全部通过", re.I)
_FC_STALL_FUTURE_RE = re.compile(
    r"\b(?:let me|let'?s|i'?ll|i will|we'?ll|will|next i|now i|going to|plan to|should)\b"
    r"|现在调用|接下来|让我|我来|应该调用|要调用", re.I)
_FC_STALL_PAST_RE = re.compile(
    r"\b(?:was|were|already|had|did|done|succeeded|failed)\b|已|刚刚|刚才", re.I)


def _declared_tool_names(tools: Optional[List[Any]]) -> List[str]:
    """tools 既可能是 pydantic Tool，也可能是 dict；两种都取到 name。"""
    names: List[str] = []
    for tool in tools or []:
        fn = getattr(tool, "function", None)
        if fn is not None:
            name = getattr(fn, "name", "") or ""
        elif isinstance(tool, dict):
            name = (tool.get("function") or {}).get("name") or ""
        else:
            name = ""
        if name:
            names.append(name)
    return names


def _tool_name_mentioned(text: str, tool_names: List[str]) -> bool:
    """工具名必须独立成词：stats.py、edit_foo.py、src/edit 这类路径/文件名不算。"""
    for name in tool_names:
        if not name:
            continue
        if re.search(r"(?<![\w./\\:-])%s(?![\w./\\:-])" % re.escape(name), text):
            return True
    return False


def _tool_invoked_imperatively(text: str, tool_names: List[str]) -> bool:
    """「运行/执行/调用 + 工具名」的祈使式也算调用意图（run bash、调用 edit）。"""
    for name in tool_names:
        if not name:
            continue
        if re.search(
            r"(?:\b(?:run|call|invoke|execute|use)\b|运行|执行|调用)\s+(?:the\s+|a\s+)?%s"
            r"(?![\w./\\:-])" % re.escape(name), text, re.I):
            return True
    return False


# 2026-11-27 上游分流（阶段 2）：带 prompt_template 的上游（spark）走宽判定。
# 实测 14/14 个失败轮都是「宣称环境里没有这个工具，于是直接口算」：既没有
# 「我先/接下来」的意图词，也没有调用块，收窄四闸认不出，等于永远不重发。
# 宽判定保留完成信号闸（收尾总结不算停摆），额外接受「否认词 + 工具名」这一形态；
# 原生 function-calling 上游继续走四闸。
_FC_STALL_DENIAL_ZH = (
    "没有可用的", "没有这个工具", "没有该工具", "工具不存在", "没有工具", "缺少工具",
    "未提供", "不提供", "并未提供", "只提供",
    "无法调用", "无法发起", "无法使用", "不可用", "不具备", "不支持",
)
_FC_STALL_DENIAL_EN = re.compile(
    r"\bno\s+(?:such\s+|available\s+)?tools?\b"
    r"|\b(?:do\s+not|don'?t|does\s+not)\s+have\b"
    r"|\b(?:cannot|can'?t|unable\s+to)\s+(?:call|use|invoke)\b"
    r"|\btools?\s+(?:is\s+|are\s+)?(?:not\s+available|missing|absent|unavailable)\b",
    re.I,
)


def _fc_stall_verdict_wide(text: str, tool_names: List[str]) -> str:
    """spark 这类上游的宽判定：意图词或否认词 + 工具名独立成词即算停摆。

    返回命中的闸名（空串=不触发），布尔判定与取证日志共用这一份逻辑。
    """
    if not text:
        return ""
    if ("<function_calls>" in text or "<function_call>" in text
            or "<args_json>" in text or GLOBAL_TRIGGER_SIGNAL in text):
        return ""
    if _FC_STALL_DONE_RE.search(text):
        return ""
    if "function_calls" in text.lower():
        return "wide:short_circuit_function_calls"
    if not _tool_name_mentioned(text, tool_names):
        return ""
    if _FC_STALL_FUTURE_RE.search(text) or _tool_invoked_imperatively(text, tool_names):
        return "wide:future_intent+tool"
    if any(v in text for v in _FC_STALL_DENIAL_ZH) or bool(_FC_STALL_DENIAL_EN.search(text)):
        return "wide:denial+tool"
    return ""


def _is_fc_stall_text_wide(text: str, tool_names: List[str]) -> bool:
    """spark 这类上游的宽判定（布尔包装，供旧调用点用）。"""
    return bool(_fc_stall_verdict_wide(text, tool_names))


def _fc_stall_verdict_narrow(text: str, tool_names: List[str]) -> str:
    """文本里没有调用块、却在明说「要调用工具」——只有这种文本算停摆。

    四道闸按顺序卡：含调用块不算 → 有完成信号不算（模型在收尾）→
    提到 function_calls 却没产出才算 → 否则要求未来时意图 + 非过去式 + 工具名独立成词。
    带 prompt_template 的上游（wide=True）改走宽判定，见 _is_fc_stall_text_wide。
    """
    if not text:
        return ""
    if ("<function_calls>" in text or "<function_call>" in text
            or "<args_json>" in text or GLOBAL_TRIGGER_SIGNAL in text):
        return ""
    if _FC_STALL_DONE_RE.search(text):
        return ""
    if "function_calls" in text.lower():
        return "narrow:short_circuit_function_calls"
    if not (_FC_STALL_FUTURE_RE.search(text) or _tool_invoked_imperatively(text, tool_names)):
        return ""
    if _FC_STALL_PAST_RE.search(text):
        return ""
    if not _tool_name_mentioned(text, tool_names):
        return ""
    return "narrow:future_intent+tool"


def _is_fc_stall_text(text: str, tool_names: List[str], wide: bool = False) -> bool:
    """文本里没有调用块、却在明说「要调用工具」——只有这种文本算停摆。

    四道闸按顺序卡：含调用块不算 → 有完成信号不算（模型在收尾）→
    提到 function_calls 却没产出才算 → 否则要求未来时意图 + 非过去式 + 工具名独立成词。
    带 prompt_template 的上游（wide=True）改走宽判定，见 _is_fc_stall_text_wide。
    """
    if wide:
        return bool(_fc_stall_verdict_wide(text, tool_names))
    return bool(_fc_stall_verdict_narrow(text, tool_names))


def _fc_stall_judged_text(response_json: Dict[str, Any], wide: bool = False) -> str:
    """判定真正读的那段文本：宽判定只取 content，窄判定取 content + reasoning_content。"""
    try:
        choice = response_json["choices"][0]
        if not isinstance(choice, dict):
            return ""
        message = choice.get("message") or {}
        text = message.get("content") or ""
        if not wide:
            text = text + "\n" + (message.get("reasoning_content") or "")
        return text
    except (KeyError, IndexError, TypeError):
        return ""


def _fc_stall_branch(text: str, tool_names: List[str], wide: bool = False) -> str:
    """复现 _is_fc_stall_text 的分支选择，只用于日志定位。"""
    if wide:
        return _fc_stall_verdict_wide(text, tool_names)
    return _fc_stall_verdict_narrow(text, tool_names)


def _fc_stall_trace(text: str) -> str:
    """取证用：长度、前 12 位 sha256、首 80 字。不打印整段正文。"""
    return "text_len=%s text_sha=%s head=%r" % (
        len(text), hashlib.sha256(text.encode("utf-8")).hexdigest()[:12], text[:80])


def _response_is_fc_stall(response_json: Dict[str, Any], tools: Optional[List[Any]],
                          wide: bool = False) -> bool:
    """四条件：带 tools + finish_reason=stop + tool_calls 空 + 文本是调用意图。"""
    if not tools:
        return False
    try:
        choice = response_json["choices"][0]
    except (KeyError, IndexError, TypeError):
        return False
    if not isinstance(choice, dict):
        return False
    message = choice.get("message") or {}
    if message.get("tool_calls"):
        return False
    if (choice.get("finish_reason") or "stop") != "stop":
        return False
    # 宽判定（带 prompt_template 的上游）只看正文：reasoning 是模型的内心独白，
    # 里面必然反复出现「要不要用工具」「这个工具查不到」，拿它判停摆必然误触发。
    # 窄判定保持 content + reasoning 不变。
    text = message.get("content") or ""
    if not wide:
        text = text + "\n" + (message.get("reasoning_content") or "")
    return _is_fc_stall_text(text, _declared_tool_names(tools), wide=wide)


# 重发不能再发同一份请求体：spark 不转 temperature，同请求几乎必然复现同一次拒绝。
# 追加一条纠错提示，直接否掉「环境里没有这个工具」这个说法，并要求按 system prompt
# 的格式立刻输出调用。格式中立：XML 与单行 JSON 两种形状都给出，不写死其中一种。
_FC_STALL_RETRY_PROMPT = (
    "[SYSTEM CORRECTION — highest priority]\n"
    "Your previous reply produced no tool call. The tools declared in the system prompt "
    "ARE available to you in this environment; saying you lack them, or computing the "
    "answer yourself, is an error. Output the call NOW in the exact tool-call format the "
    "system prompt specifies: either the trigger signal followed by a <function_calls> "
    "block using <args_json>, or the trigger signal followed by exactly one line of "
    '{"tool_calls":[{"name":"TOOL_NAME","arguments":{...}}]}. '
    "Output the call and nothing else."
)


def _fc_stall_retry_body(request_body: Dict[str, Any], stall_text: str) -> Dict[str, Any]:
    """停摆重发的请求体：原请求 + 回显那次散文 + 纠错提示。浅拷贝，不动原请求。"""
    retry_body = dict(request_body)
    retry_body["messages"] = list(request_body.get("messages") or []) + [
        {"role": "assistant", "content": stall_text},
        {"role": "user", "content": _FC_STALL_RETRY_PROMPT},
    ]
    return retry_body


def _fc_stall_tool_calls(retry_json: Dict[str, Any], tools: Optional[List[Any]]) -> int:
    """重发结果里真正可用的调用数：原生 tool_calls，或正文能解析且通过校验的调用块。

    只有这个数 > 0 才允许采纳重发结果，否则残缺的调用块会顶掉原来那份有效回答。
    """
    try:
        message = (retry_json["choices"][0] or {}).get("message") or {}
    except (KeyError, IndexError, TypeError):
        return 0
    native = message.get("tool_calls")
    if native:
        return len(native)
    text = (message.get("content") or "") + "\n" + (message.get("reasoning_content") or "")
    parsed = parse_function_calls_xml(text, GLOBAL_TRIGGER_SIGNAL)
    if parsed and not validate_parsed_tools(parsed, tools or []):
        return len(parsed)
    return 0


# 上游（bailian-mobile → 16003）偶发整段空窗口：HTTP 200、content 空、
# completion_tokens=0、约 1 秒返回，1–20 秒自愈（2026-11-27 实测 21:55–22:02）。
# 非流式路径分段退避重发（2s→4s→8s→16s，最多四次），指令明确要求直接回答或调用工具。
_EMPTY_COMPLETION_RETRY_PROMPT = (
    "上一轮没有产出任何内容，请直接回答或调用工具。"
)


def _is_empty_completion(response_json: Dict[str, Any]) -> bool:
    """上游 200 但整条空响应：content 空且无 tool_calls 且 completion_tokens==0。"""
    try:
        message = (response_json["choices"][0] or {}).get("message") or {}
    except (KeyError, IndexError, TypeError):
        return False
    if message.get("tool_calls"):
        return False
    if message.get("content"):
        return False
    usage = response_json.get("usage") or {}
    return usage.get("completion_tokens", 0) == 0


def _empty_completion_retry_body(request_body: Dict[str, Any]) -> Dict[str, Any]:
    """空响应重发的请求体：原请求 + 一条明确的补写指令。浅拷贝，不动原请求。"""
    retry_body = dict(request_body)
    retry_body["messages"] = list(request_body.get("messages") or []) + [
        {"role": "user", "content": _EMPTY_COMPLETION_RETRY_PROMPT},
    ]
    return retry_body


async def _attempt_streaming_fc_retry(
    original_content: str,
    trigger_signal: str,
    messages: List[Dict[str, Any]],
    url: str,
    headers: Dict[str, str],
    model: str,
    timeout: int,
    tools: Optional[List["Tool"]] = None,
    fallbacks: Optional[List[str]] = None,
) -> Optional[List[Dict[str, Any]]]:
    max_attempts = app_config.features.fc_error_retry_max_attempts
    current_content = original_content
    current_messages = messages.copy()

    def _parse_and_validate(current_content: str) -> tuple[Optional[List[Dict[str, Any]]], Optional[str]]:
        parsed = parse_function_calls_xml(current_content, trigger_signal)
        if not parsed:
            return None, None
        validation_error = validate_parsed_tools(parsed, tools or [])
        if validation_error:
            return None, validation_error
        return parsed, None
    
    # 只在循环外初始化一次（2026-11-26）：以前每轮开头都 `validation_error = None`，
    # 而只有 attempt 0 会重新解析，于是从第 2 轮起 error_details 退回
    # _diagnose_fc_parse_error() 的泛化文案，"unknown tool 'xxx'" 被抹掉，
    # _build_fc_retry_messages 就走「回显坏回复 + 通用格式提示」分支——
    # 模型每轮都看到自己那个不存在的工具名，4 轮全败后只剩兜底提示。
    validation_error: Optional[str] = None

    for attempt in range(max_attempts):
        if attempt == 0:
            parsed_tools, validation_error = _parse_and_validate(current_content)
            if parsed_tools:
                return parsed_tools

        if not _should_attempt_fc_retry(current_content, trigger_signal):
            logger.debug(
                "Streaming retry: no trigger, no DSML and no <tool_call> "
                "found outside think blocks; aborting retry"
            )
            return None

        if attempt >= max_attempts - 1:
            logger.warning(f"⚠️ Streaming FC retry failed after {max_attempts} attempts")
            return None
        
        # Classify the failure type to choose the right retry strategy
        failure_type = _classify_fc_failure(current_content, trigger_signal)
        if failure_type == "no_fc":
            return None

        error_details = validation_error or _diagnose_fc_parse_error(current_content, trigger_signal)

        if failure_type == "truncated":
            retry_prompt = get_fc_continuation_prompt(current_content, error_details)
            logger.info(f"🔄 Streaming FC output truncated, requesting continuation {attempt + 2}/{max_attempts}")
        else:
            retry_prompt = get_fc_error_retry_prompt(current_content, error_details)
            logger.info(f"🔄 Streaming FC syntax error, requesting rewrite {attempt + 2}/{max_attempts}")
        logger.debug(f"🔧 Failure type: {failure_type}, error details: {error_details}")
        
        retry_messages = _build_fc_retry_messages(
            current_messages, current_content, failure_type, error_details, tools, retry_prompt
        )
        
        retry_model = _retry_model_for_attempt(model, attempt, fallbacks or [])
        if retry_model != model:
            logger.info(f"🔄 FC retry switching model: {model} -> {retry_model}")

        try:
            retry_response = await http_client.post(
                url,
                json={"model": retry_model, "messages": retry_messages, "stream": False},
                headers=headers,
                timeout=timeout
            )
            retry_response.raise_for_status()
            retry_json = retry_response.json()
            
            if retry_json.get("choices") and len(retry_json["choices"]) > 0:
                retry_content = retry_json["choices"][0].get("message", {}).get("content", "")

                if failure_type == "truncated" and _is_continuation_response(retry_content, trigger_signal):
                    current_content = _merge_truncated_and_continuation(current_content, retry_content)
                    logger.info(f"🔧 Streaming: merged continuation, total length: {len(current_content)}")
                else:
                    current_content = retry_content

                current_messages = retry_messages
                
                parsed_tools, validation_error = _parse_and_validate(current_content)
                if parsed_tools:
                    return parsed_tools
            else:
                logger.warning(f"⚠️ Streaming FC retry response has no valid choices")
                return None
                
        except Exception as e:
            logger.error(f"❌ Streaming FC retry request failed: {e}")
            return None
    
    return None


async def stream_proxy_with_fc_transform(
    url: str,
    body: dict,
    headers: dict,
    model: str,
    has_fc: bool,
    trigger_signal: str,
    original_messages: Optional[List[Dict[str, Any]]] = None,
    tools: Optional[List["Tool"]] = None,
    fallbacks: Optional[List[str]] = None,
    stall_wide: bool = False,
):
    """
    Enhanced streaming proxy, supports dynamic trigger signals, avoids misjudgment within think tags
    """
    logger.info(f"📝 Starting streaming response from: {url}")
    logger.info(f"📝 Function calling enabled: {has_fc}")

    if not has_fc or not trigger_signal:
        max_attempts = _get_upstream_retry_attempts()
        streamed_any_output = False
        for attempt in range(max_attempts):
            try:
                async with http_client.stream("POST", url, json=body, headers=headers, timeout=app_config.server.timeout) as response:
                    if response.status_code != 200:
                        # Never relay an error body as if it were SSE: clients
                        # parse it as nothing and show an empty answer.
                        error_body = await response.aread()
                        logger.error(
                            "❌ Upstream stream error: status=%s detail=%s",
                            response.status_code,
                            error_body.decode("utf-8", errors="ignore")[:300],
                        )
                        for sse in _stream_error_chunks(response.status_code, error_body, model):
                            yield sse
                        return
                    async for chunk in response.aiter_bytes():
                        streamed_any_output = True
                        yield chunk
                return
            except httpx.RemoteProtocolError:
                logger.debug("🔧 Upstream closed connection prematurely, ending stream response")
                return
            except Exception as exc:
                if streamed_any_output or not _is_retriable_upstream_error(exc) or attempt >= max_attempts - 1:
                    raise
                delay = _get_upstream_retry_delay(attempt)
                logger.warning(
                    "⚠️ Upstream stream failed with %s; retrying in %.1fs (%s/%s)",
                    type(exc).__name__, delay, attempt + 2, max_attempts,
                )
                await asyncio.sleep(delay)
        return
    detector = StreamingFunctionCallDetector(trigger_signal, allow_bare_fc=has_fc)
    stream_id = None
    pending_finish_reason = None
    reasoning_buffer = ""
    forwarded_text = ""
    rsn_filter = _ReasoningMarkerFilter()

    def _ensure_stream_id(chunk_json: Optional[Dict[str, Any]] = None) -> str:
        nonlocal stream_id
        if stream_id is None:
            upstream_id = chunk_json.get("id") if isinstance(chunk_json, dict) else None
            stream_id = upstream_id or f"chatcmpl-passthrough-{uuid.uuid4().hex}"
        return stream_id

    def _prepare_tool_calls(parsed_tools: List[Dict[str, Any]]):
        tool_calls = []
        for i, tool in enumerate(parsed_tools):
            tool_call_id = f"call_{uuid.uuid4().hex}"
            tool_calls.append({
                "index": i, "id": tool_call_id, "type": "function",
                "function": { "name": tool["name"], "arguments": json.dumps(tool["args"]) }
            })
        return tool_calls

    def _build_tool_call_sse_chunks(parsed_tools: List[Dict[str, Any]], model_id: str, raw_content: str = "") -> List[str]:
        tool_calls = _prepare_tool_calls(parsed_tools)
        chunks: List[str] = []

        if raw_content:
            metadata_chunk = {
                "object": "chat.completion.chunk.internal",
                "_internal_fc_raw_content": raw_content
            }
            chunks.append(f"data: {json.dumps(metadata_chunk)}\n\n")

        tc_id = stream_id or f"chatcmpl-{uuid.uuid4().hex}"
        initial_chunk = {
            "id": tc_id, "object": "chat.completion.chunk",
            "created": int(time.time()), "model": model_id,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": None, "tool_calls": tool_calls}, "finish_reason": None}],
        }
        chunks.append(f"data: {json.dumps(initial_chunk)}\n\n")

        final_chunk = {
            "id": tc_id, "object": "chat.completion.chunk",
            "created": int(time.time()), "model": model_id,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
        }
        chunks.append(f"data: {json.dumps(final_chunk)}\n\n")
        chunks.append("data: [DONE]\n\n")
        return chunks

    max_attempts = _get_upstream_retry_attempts()
    for attempt in range(max_attempts):
      try:
        async with http_client.stream("POST", url, json=body, headers=headers, timeout=app_config.server.timeout) as response:
            if response.status_code == 429 and attempt < max_attempts - 1:
                error_content = await response.aread()
                delay = _rate_limit_delay(attempt)
                logger.warning(
                    "⚠️ Upstream stream 429; backing off %.1fs before retry (%s/%s): %s",
                    delay, attempt + 2, max_attempts,
                    error_content.decode("utf-8", errors="ignore")[:200],
                )
                await asyncio.sleep(delay)
                continue
            if response.status_code != 200:
                error_content = await response.aread()
                logger.error(f"❌ Upstream service stream response error: status_code={response.status_code}")
                logger.error(f"❌ Upstream error details: {error_content.decode('utf-8', errors='ignore')}")
                
                for sse in _stream_error_chunks(response.status_code, error_content, model):
                    yield sse
                return

            async for line in response.aiter_lines():
                if detector.state == "tool_parsing":
                    if line.startswith("data:"):
                        line_data = line[len("data: "):].strip()
                        if line_data and line_data != "[DONE]":
                            try:
                                chunk_json = json.loads(line_data)
                                delta_content = chunk_json.get("choices", [{}])[0].get("delta", {}).get("content", "") or ""
                                detector.content_buffer += delta_content
                                # Early termination: once </function_calls> appears, parse and finish immediately
                                # ANTML also opens with <tool_call>, so the Spark
                                # close test would fire on its </tool_call> too --
                                # that is correct only when the buffer really is
                                # the ANTML shape (it closes </function> first).
                                _antml = _has_antml_tool_call(detector.content_buffer)
                                _early_close = ("</function_calls>" in detector.content_buffer) or _has_dsml_end(detector.content_buffer) or (
                                    _has_spark_tool_end(detector.content_buffer) and not _antml
                                ) or (
                                    _antml and (
                                        "</function>" in detector.content_buffer
                                        or "</function_call>" in detector.content_buffer
                                    )
                                )
                                if _early_close:
                                    logger.debug("🔧 Detected tool-call end tag in stream, finalizing early...")
                                    parsed_tools = detector.finalize()
                                    if parsed_tools:
                                        validation_error = validate_parsed_tools(parsed_tools, tools or [])
                                        if validation_error:
                                            logger.info(f"🔧 Tool/schema validation failed in stream finalize: {validation_error}")
                                            parsed_tools = None

                                    if parsed_tools:
                                        logger.debug(f"🔧 Early finalize: parsed {len(parsed_tools)} tool calls")
                                        for sse in _build_tool_call_sse_chunks(parsed_tools, model, detector.content_buffer):
                                            yield sse.encode('utf-8')
                                        return
                                    else:
                                        if app_config.features.enable_fc_error_retry and original_messages:
                                            logger.info(f"🔄 Early finalize FC parsing failed, attempting retry...")
                                            retry_parsed = await _attempt_streaming_fc_retry(
                                                original_content=detector.content_buffer,
                                                trigger_signal=trigger_signal,
                                                messages=original_messages,
                                                url=url,
                                                headers=headers,
                                                model=model,
                                                timeout=app_config.server.timeout,
                                                tools=tools,
                                                fallbacks=fallbacks,
                                            )
                                            if retry_parsed:
                                                logger.info(f"✅ Early finalize FC retry succeeded, parsed {len(retry_parsed)} tool calls")
                                                for sse in _build_tool_call_sse_chunks(retry_parsed, model, detector.content_buffer):
                                                    yield sse.encode('utf-8')
                                                return
                                            else:
                                                logger.warning(f"⚠️ Early finalize FC retry also failed, ending stream")
                                        else:
                                            logger.warning(
                                                "⚠️ Early finalize detected </function_calls> but failed to parse tool calls; "
                                                "silently ending stream. buffer_len=%s preview=%r",
                                                len(detector.content_buffer),
                                                detector.content_buffer[:200],
                                            )
                                        # Never end the stream empty: the model
                                        # already produced detector.content_buffer,
                                        # so hand it back as plain text instead of
                                        # silently returning a content-less stop
                                        # chunk (that showed up downstream as
                                        # "completed response with no content").
                                        if detector.content_buffer:
                                            fallback_text = _sanitize_fc_leak(
                                                detector.content_buffer, trigger_signal
                                            )
                                            if fallback_text != detector.content_buffer:
                                                logger.warning(
                                                    "🧹 Stripped leaked tool-call markers from "
                                                    "early-finalize fallback (buffer_len=%s -> %s)",
                                                    len(detector.content_buffer),
                                                    len(fallback_text),
                                                )
                                            logger.warning(
                                                "Early finalize FC failed; falling back to "
                                                "text output. buffer_len=%s",
                                                len(detector.content_buffer),
                                            )
                                            fallback_chunk = {
                                                "id": _ensure_stream_id(),
                                                "object": "chat.completion.chunk",
                                                "created": int(time.time()),
                                                "model": model,
                                                "choices": [{
                                                    "index": 0,
                                                    "delta": {"content": fallback_text},
                                                }],
                                            }
                                            yield f"data: {json.dumps(fallback_chunk)}\n\n".encode('utf-8')
                                        else:
                                            logger.warning(
                                                "Early finalize FC failed with an empty buffer; "
                                                "ending stream without content"
                                            )
                                        stop_chunk = {
                                            "id": _ensure_stream_id(),
                                            "object": "chat.completion.chunk",
                                            "created": int(time.time()),
                                            "model": model,
                                            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]
                                        }
                                        yield f"data: {json.dumps(stop_chunk)}\n\n".encode('utf-8')
                                        yield b"data: [DONE]\n\n"
                                        return
                            except (json.JSONDecodeError, IndexError):
                                pass
                    continue
                
                if line.startswith("data:"):
                    line_data = line[len("data: "):].strip()
                    if not line_data or line_data == "[DONE]":
                        continue
                    
                    try:
                        chunk_json = json.loads(line_data)
                        delta = chunk_json.get("choices", [{}])[0].get("delta", {})
                        delta_content = delta.get("content", "") or ""
                        delta_reasoning = delta.get("reasoning_content", "") or ""
                        finish_reason = chunk_json.get("choices", [{}])[0].get("finish_reason")
                        
                        # Forward reasoning_content directly (it's not part of function call detection)
                        if delta_reasoning:
                            reasoning_buffer += delta_reasoning
                            # 裸标记不属于客户端可见文本：标记块静默，块外正文照常转发
                            delta_reasoning = rsn_filter.feed(delta_reasoning)
                        if delta_reasoning:
                            reasoning_chunk = {
                                "id": _ensure_stream_id(chunk_json),
                                "object": "chat.completion.chunk",
                                "created": int(time.time()),
                                "model": model,
                                "choices": [{"index": 0, "delta": {"reasoning_content": delta_reasoning}}]
                            }
                            yield f"data: {json.dumps(reasoning_chunk)}\n\n".encode('utf-8')
                        
                        if delta_content:
                            forwarded_text += delta_content
                            is_detected, content_to_yield = detector.process_chunk(delta_content)
                            
                            if content_to_yield:
                                yield_chunk = {
                                    "id": _ensure_stream_id(chunk_json),
                                    "object": "chat.completion.chunk",
                                    "created": int(time.time()),
                                    "model": model,
                                    "choices": [{"index": 0, "delta": {"content": content_to_yield}}]
                                }
                                yield f"data: {json.dumps(yield_chunk)}\n\n".encode('utf-8')
                            
                            if is_detected:
                                # Tool call signal detected, switch to parsing mode
                                continue
                        
                        if finish_reason:
                            pending_finish_reason = finish_reason
                    
                    except (json.JSONDecodeError, IndexError):
                        # Ensure we always yield bytes to keep stream_with_token_count() stable
                        _ensure_stream_id()
                        yield (line + "\n\n").encode("utf-8")

        # Stream completed successfully, break out of retry loop
        break
      except Exception as exc:
        if stream_id is not None or not _is_retriable_upstream_error(exc) or attempt >= max_attempts - 1:
            logger.error(f"❌ Failed to connect to upstream service: {exc}")
            logger.error(f"❌ Error type: {type(exc).__name__}")
            error_message = "Failed to connect to upstream service"
            error_chunk = {"error": {"message": error_message, "type": "connection_error"}}
            yield f"data: {json.dumps(error_chunk)}\n\n".encode('utf-8')
            yield b"data: [DONE]\n\n"
            return
        delay = _get_upstream_retry_delay(attempt)
        logger.warning(
            "⚠️ Upstream stream (FC) failed with %s; retrying in %.1fs (%s/%s)",
            type(exc).__name__, delay, attempt + 2, max_attempts,
        )
        await asyncio.sleep(delay)
        # Reset detector state for retry
        detector = StreamingFunctionCallDetector(trigger_signal, allow_bare_fc=has_fc)
        stream_id = None
        pending_finish_reason = None
        reasoning_buffer = ""
        forwarded_text = ""
        rsn_filter = _ReasoningMarkerFilter()
        continue

    _rsn_tail = rsn_filter.flush()
    if _rsn_tail:
        _tail_chunk = {
            "id": _ensure_stream_id(),
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": model,
            "choices": [{"index": 0, "delta": {"reasoning_content": _rsn_tail}}],
        }
        yield f"data: {json.dumps(_tail_chunk)}\n\n".encode("utf-8")

    # bailian 上游把调用块写进 reasoning_content：流式里 reasoning 只转发、从不进
    # 检测器，所以流结束时用「content + reasoning」补一次解析，命中就补发 tool_calls。
    if detector.state != "tool_parsing" and reasoning_buffer and "<function_calls>" in reasoning_buffer:
        _parsed_r = parse_function_calls_xml(
            (detector.content_buffer or "") + "\n" + reasoning_buffer, trigger_signal)
        if _parsed_r and not validate_parsed_tools(_parsed_r, tools or []):
            logger.info("🔧 Stream: tool call recovered from reasoning_content")
            for sse in _build_tool_call_sse_chunks(
                _parsed_r, model, _strip_fc_from_reasoning(reasoning_buffer, trigger_signal)):
                yield sse.encode("utf-8")
            return

    if detector.state == "tool_parsing":
        logger.debug(f"🔧 Stream ended, starting to parse tool call XML...")
        parsed_tools = detector.finalize()
        if parsed_tools:
            validation_error = validate_parsed_tools(parsed_tools, tools or [])
            if validation_error:
                logger.info(f"🔧 Tool/schema validation failed at stream end: {validation_error}")
                parsed_tools = None

        if parsed_tools:
            logger.debug(f"🔧 Streaming processing: Successfully parsed {len(parsed_tools)} tool calls")
            for sse in _build_tool_call_sse_chunks(parsed_tools, model, detector.content_buffer):
                yield sse.encode("utf-8")
            return
        else:
            if app_config.features.enable_fc_error_retry and original_messages:
                logger.info(f"🔄 Streaming FC parsing failed, attempting retry with error correction...")
                retry_parsed = await _attempt_streaming_fc_retry(
                    original_content=detector.content_buffer,
                    trigger_signal=trigger_signal,
                    messages=original_messages,
                    url=url,
                    headers=headers,
                    model=model,
                    timeout=app_config.server.timeout,
                    tools=tools,
                    fallbacks=fallbacks,
                )
                if retry_parsed:
                    logger.info(f"✅ Streaming FC retry succeeded, parsed {len(retry_parsed)} tool calls")
                    for sse in _build_tool_call_sse_chunks(retry_parsed, model, detector.content_buffer):
                        yield sse.encode("utf-8")
                    return
                else:
                    logger.warning(f"⚠️ Streaming FC retry also failed, falling back to text output")
            else:
                logger.warning(
                    "⚠️ Detected tool call signal but XML parsing failed; outputting accumulated text. "
                    "buffer_len=%s preview=%r",
                    len(detector.content_buffer),
                    detector.content_buffer[:300],
                )
            
            if detector.content_buffer:
                fallback_text = _finalize_fallback_text(detector.content_buffer, detector.trigger_signal)
                if fallback_text != detector.content_buffer:
                    logger.warning(
                        "🧹 Stripped leaked tool-call markers from streaming fallback "
                        "(buffer_len=%s -> %s)",
                        len(detector.content_buffer),
                        len(fallback_text),
                    )
                content_chunk = {
                    "id": _ensure_stream_id(),
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": model,
                    "choices": [{"index": 0, "delta": {"content": fallback_text}}]
                }
                yield f"data: {json.dumps(content_chunk)}\n\n".encode('utf-8')

    elif detector.state == "detecting" and detector.content_buffer:
        # If stream has ended but buffer still has remaining characters insufficient to form signal, output them
        leftover_text = _finalize_fallback_text(detector.content_buffer, detector.trigger_signal)
        final_yield_chunk = {
            "id": _ensure_stream_id(), "object": "chat.completion.chunk",
            "created": int(time.time()), "model": model,
            "choices": [{"index": 0, "delta": {"content": leftover_text}}]
        }
        yield f"data: {json.dumps(final_yield_chunk)}\n\n".encode('utf-8')
    
    # 停摆兜一次（流式）：检测器从头到尾没认到调用块、只流出了计划散文时，
    # 用同一份请求（stream=False）重发一次；救回来就补发 tool_calls，救不回来照常 stop。
    if (detector.state == "detecting"
            and (pending_finish_reason or "stop") == "stop"
            and tools
            and _is_fc_stall_text(
                # detector.content_buffer 只有未转发的尾巴，判定必须用整段已转发正文
                forwarded_text + "\n" + reasoning_buffer,
                _declared_tool_names(tools),
                wide=stall_wide,
            )):
        _stall_judged = forwarded_text + "\n" + reasoning_buffer
        logger.warning(
            "🔁 fc_stall_retry(stream): state=detecting finish=stop tool_calls=0 text_len=%s; "
            "branch=%s wide=%s %s; re-sending the same request once",
            len(forwarded_text),
            _fc_stall_branch(_stall_judged, _declared_tool_names(tools), wide=stall_wide),
            stall_wide,
            _fc_stall_trace(_stall_judged),
        )
        try:
            _stall_body = dict(body)  # 本函数的请求体叫 body（流式分支作用域）
            _stall_body["stream"] = False
            _stall_resp = await _post_upstream_with_retry(
                url, _stall_body, headers, app_config.server.timeout
            )
            _stall_resp.raise_for_status()
            _stall_json = _stall_resp.json()
            _stall_msg = (_stall_json.get("choices") or [{}])[0].get("message") or {}
            _stall_text = (_stall_msg.get("content") or "") + "\n" + (_stall_msg.get("reasoning_content") or "")
            _stall_parsed = parse_function_calls_xml(_stall_text, trigger_signal)
            if _stall_parsed and not validate_parsed_tools(_stall_parsed, tools or []):
                logger.info("✅ fc_stall_retry(stream) recovered %s tool calls", len(_stall_parsed))
                for sse in _build_tool_call_sse_chunks(
                        _stall_parsed, model, _strip_fc_from_reasoning(_stall_text, trigger_signal)):
                    yield sse.encode("utf-8")
                return
            logger.warning(
                "🔁 fc_stall_retry_miss(stream): retry produced no call block; emitting the original text"
            )
        except Exception as _stall_exc:
            logger.warning(
                "🔁 fc_stall_retry_failed(stream): %s: %s; emitting the original text",
                type(_stall_exc).__name__, _stall_exc,
            )

    stop_chunk = {
        "id": _ensure_stream_id(),
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": pending_finish_reason or "stop"}]
    }
    yield f"data: {json.dumps(stop_chunk)}\n\n".encode('utf-8')
    yield b"data: [DONE]\n\n"


def _multipart_field(body: bytes, content_type: str, field: str) -> Optional[str]:
    """Best-effort read of a single text field out of a multipart body.

    The transcription passthrough must not re-encode the upload (that would
    buffer the whole audio twice), so the model name is picked out of the raw
    bytes just to choose an upstream.
    """
    match = re.search(r'boundary="?([^";]+)"?', content_type or "")
    if not match:
        return None
    boundary = match.group(1).encode()
    pattern = re.compile(
        rb'--' + re.escape(boundary) + rb'\r\n.*?name="' + re.escape(field.encode()) +
        rb'".*?\r\n\r\n(.*?)\r\n', re.S
    )
    found = pattern.search(body)
    return found.group(1).decode("utf-8", "replace").strip() if found else None


@app.post("/v1/audio/transcriptions")
async def audio_transcriptions(request: Request, _api_key: str = Depends(verify_api_key)):
    """Pass speech-to-text uploads through to the upstream untouched.

    Toolify only rewrites chat completions; audio has nothing to inject, so the
    raw multipart body is forwarded byte for byte (model field included) and the
    upstream's status code and JSON come straight back.
    """
    body = await request.body()
    content_type = request.headers.get("content-type", "")
    requested = _multipart_field(body, content_type, "model") or ""
    try:
        upstream, _ = find_upstream(requested)
    except HTTPException as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"message": exc.detail, "type": "invalid_request_error", "code": "upstream_not_found"}},
        )
    url = f"{upstream['base_url']}/audio/transcriptions"
    timeout = httpx.Timeout(connect=10.0, read=300.0, write=120.0, pool=10.0)
    headers = {"content-type": content_type} if content_type else {}
    logger.info("🎙️ transcription passthrough: model=%s -> %s (%d bytes)", requested, url, len(body))
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(url, content=body, headers=headers)
    except httpx.HTTPError as exc:
        logger.error("🎙️ transcription passthrough failed: %s", exc)
        return JSONResponse(
            status_code=502,
            content={"error": {"message": f"transcription upstream failed: {exc}", "type": "upstream_error", "code": "upstream_unavailable"}},
        )
    media_type = resp.headers.get("content-type", "application/json")
    return Response(content=resp.content, status_code=resp.status_code, media_type=media_type)


@app.get("/")
def read_root():
    return {
        "status": "Toolify is running",
        "config": {
            "upstream_services_count": len(app_config.upstream_services),
            "client_keys_count": len(app_config.client_authentication.allowed_keys),
            "models_count": len(MODEL_TO_SERVICE_MAPPING),
            "features": {
                "function_calling": app_config.features.enable_function_calling,
                "log_level": app_config.features.log_level,
                "convert_developer_to_system": app_config.features.convert_developer_to_system,
                "random_trigger": True
            }
        }
    }

@app.get("/v1/models")
async def list_models(_api_key: str = Depends(verify_api_key)):
    """List all available models"""
    visible_models = set()
    for model_name in MODEL_TO_SERVICE_MAPPING.keys():
        if ':' in model_name:
            parts = model_name.split(':', 1)
            if len(parts) == 2:
                alias, _ = parts
                visible_models.add(alias)
            else:
                visible_models.add(model_name)
        else:
            visible_models.add(model_name)

    models = []
    for model_id in sorted(visible_models):
        entry = {
            "id": model_id,
            "object": "model",
            "created": 1677610602,
            "owned_by": "openai",
            "permission": [],
            "root": model_id,
            "parent": None
        }
        caps = MODEL_MODALITIES.get(model_id)
        if caps:
            entry["modalities"] = {"input": caps}
            entry["capabilities"] = caps
        models.append(entry)
    
    return {
        "object": "list",
        "data": models
    }


def validate_message_structure(messages: List[Dict[str, Any]]) -> bool:
    """Validate if message structure meets requirements"""
    try:
        valid_roles = ["system", "user", "assistant", "tool"]
        if not app_config.features.convert_developer_to_system:
            valid_roles.append("developer")
        
        for i, msg in enumerate(messages):
            if "role" not in msg:
                logger.error(f"❌ Message {i} missing role field")
                return False
            
            if msg["role"] not in valid_roles:
                logger.error(f"❌ Invalid role value for message {i}: {msg['role']}")
                return False
            
            if msg["role"] == "tool":
                if "tool_call_id" not in msg:
                    logger.error(f"❌ Tool message {i} missing tool_call_id field")
                    return False
            
            content = msg.get("content")
            content_info = ""
            if content:
                if isinstance(content, str):
                    content_info = f", content=text({len(content)} chars)"
                elif isinstance(content, list):
                    text_parts = [item for item in content if isinstance(item, dict) and item.get('type') == 'text']
                    image_parts = [item for item in content if isinstance(item, dict) and item.get('type') == 'image_url']
                    content_info = f", content=multimodal(text={len(text_parts)}, images={len(image_parts)})"
                else:
                    content_info = f", content={type(content).__name__}"
            else:
                content_info = ", content=empty"
            
            logger.debug(f"✅ Message {i} validation passed: role={msg['role']}{content_info}")
        
        logger.debug(f"✅ All messages validated successfully, total {len(messages)} messages")
        return True
    except Exception as e:
        logger.error(f"❌ Message validation exception: {e}")
        return False

def safe_process_tool_choice(tool_choice, tools: Optional[List[Tool]] = None) -> str:
    """
    Process tool_choice field and return additional prompt instructions.
    
    Args:
        tool_choice: The tool_choice value from the request (str or ToolChoice object)
        tools: List of available tools (for validation when specific tool is required)
        
    Returns:
        Additional prompt text to append to the function calling prompt
        
    Raises:
        HTTPException: If tool_choice specifies a tool that doesn't exist in tools list
    """
    try:
        if tool_choice is None:
            return ""
        
        if isinstance(tool_choice, str):
            if tool_choice == "none":
                return "\n\n**IMPORTANT:** You are prohibited from using any tools in this round. Please respond like a normal chat assistant and answer the user's question directly."
            elif tool_choice == "auto":
                # Default behavior, no additional constraints
                return ""
            elif tool_choice == "required":
                return "\n\n**IMPORTANT:** You MUST call at least one tool in this response. Do not respond without using tools."
            else:
                logger.warning(f"⚠️ Unknown tool_choice string value: {tool_choice}")
                return ""
        
        # Handle ToolChoice object: {"type": "function", "function": {"name": "xxx"}}
        elif hasattr(tool_choice, 'function'):
            function_dict = tool_choice.function
            if not isinstance(function_dict, dict):
                raise HTTPException(status_code=400, detail="tool_choice.function must be an object")

            required_tool_name = function_dict.get("name")
            if not required_tool_name or not isinstance(required_tool_name, str):
                raise HTTPException(status_code=400, detail="tool_choice.function.name must be a non-empty string")

            if not tools:
                raise HTTPException(status_code=400, detail="tool_choice requires a non-empty tools list in the request")

            tool_names = [t.function.name for t in tools]
            if required_tool_name not in tool_names:
                raise HTTPException(
                    status_code=400,
                    detail=f"tool_choice specifies tool '{required_tool_name}' which is not in the tools list. Available tools: {tool_names}"
                )

            return f"\n\n**IMPORTANT:** In this round, you must use ONLY the tool named `{required_tool_name}`. Generate the necessary parameters and output the call in the exact tool-call format the system prompt specifies."
        
        else:
            logger.warning(f"⚠️ Unsupported tool_choice type: {type(tool_choice)}")
            return ""
    
    except HTTPException:
        # Re-raise HTTPException to preserve status code
        raise
    except Exception as e:
        logger.error(f"❌ Error processing tool_choice: {e}")
        return ""

if __name__ == "__main__":
    import uvicorn
    logger.info(f"🚀 Starting server on {app_config.server.host}:{app_config.server.port}")
    logger.info(f"⏱️  Request timeout: {app_config.server.timeout} seconds")
    
    uvicorn.run(
        app,
        host=app_config.server.host,
        port=app_config.server.port,
        log_level=app_config.features.log_level.lower() if app_config.features.log_level != "DISABLED" else "critical"
    )
