import os
import json
import time
import logging
from datetime import datetime, timezone
from pathlib import Path
from groq import Groq

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
MODEL         = "llama-3.3-70b-versatile"
REGISTRY_FILE = Path("_registry.json")
OUTPUT_DIR    = Path("output")
LOG_FILE      = Path("generator.log")

# Delay entre llamadas para no saturar rate limit de Groq
DELAY_BETWEEN_CALLS = 3  # segundos

# ---------------------------------------------------------------------------
# LOGGING
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# PROMPT
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are an expert software documentation parser and JSON generator.
Your task is to analyze a library, package, API, or tool and generate a structured JSON entry following a modular documentation schema.

## GOAL
Produce a clean, concise, and structured JSON representation of the library with summarized documentation.

## RULES
- Be concise but informative
- Do NOT include unnecessary or empty fields
- Only include fields when you have reliable information
- Prefer short descriptions (1 sentence)
- Use clear, developer-friendly language
- Infer missing obvious data when safe (e.g., type: "library", "api", etc.)
- If a schema section does not apply to this library, set it to null
- Return ONLY valid JSON. No explanations, no markdown, no code fences.

## OUTPUT FORMAT — FULL SCHEMA

{
  "id": string,
  "type": string,
  "name": string,
  "description": string,
  "version": string,
  "registry": string,
  "ecosystem": string,
  "installation": string,
  "repository": string,
  "docs": string,
  "platform": string[],
  "tags": string[],
  "updated": string,
  "related": string[],

  "schemas": {

    "framework": {
      "type": "framework",
      "modules": [
        {
          "name": string,
          "description": string,
          "members": [
            {
              "name": string,
              "type": "function" | "class" | "component" | "hook" | "property" | "event",
              "description": string,
              "params": [ { "name": string, "type": string, "optional": boolean } ],
              "returns": string,
              "async": boolean,
              "source": "docs" | "inferred" | "readme",
              "example": string
            }
          ]
        }
      ]
    } | null,

    "api": {
      "type": "api",
      "base_url": string,
      "auth": {
        "type": "bearer" | "api_key" | "oauth2" | "none",
        "header": string,
        "format": string,
        "docs": string
      },
      "endpoints": [
        {
          "group": string,
          "description": string,
          "routes": [
            {
              "method": "GET" | "POST" | "PUT" | "DELETE" | "PATCH",
              "path": string,
              "description": string,
              "source": "docs" | "inferred",
              "parameters": [
                { "name": string, "in": "query" | "path" | "header" | "body", "type": string, "required": boolean }
              ],
              "response": string,
              "example": string
            }
          ]
        }
      ]
    } | null,

    "cli": {
      "type": "cli",
      "command": string,
      "description": string,
      "commands": [
        {
          "name": string,
          "description": string,
          "flags": [ { "name": string, "description": string } ]
        }
      ]
    } | null,

    "sdk": {
      "type": "sdk",
      "description": string,
      "sdks": [
        { "language": string, "package": string, "registry": string }
      ]
    } | null,

    "config": {
      "type": "config",
      "description": string,
      "fields": [
        {
          "name": string,
          "type": string,
          "required": boolean,
          "description": string
        }
      ]
    } | null

  }
}"""


def build_user_prompt(lib: dict) -> str:
    return f"""Library/API name: {lib['name']}
Ecosystem: {lib['ecosystem']}
Registry: {lib['registry']}
Docs URL: {lib.get('docs_url', 'N/A')}
Tier (importance): {lib.get('tier', 'N/A')}

Analyze this library thoroughly and return the complete JSON schema.
Include ONLY schemas that actually apply to this library (set others to null).
Cover the most important and commonly used modules, methods, endpoints, and commands.
Focus on practical developer usage."""


# ---------------------------------------------------------------------------
# REGISTRY HELPERS
# ---------------------------------------------------------------------------

def load_registry() -> dict:
    if not REGISTRY_FILE.exists():
        log.error(f"Registry file not found: {REGISTRY_FILE}")
        raise FileNotFoundError(f"{REGISTRY_FILE} not found")
    with open(REGISTRY_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def save_registry(registry: dict) -> None:
    registry["meta"]["last_updated"] = datetime.now(timezone.utc).isoformat()
    with open(REGISTRY_FILE, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2, ensure_ascii=False)


def update_library_status(
    registry: dict,
    lib_id: str,
    status: str,
    error: str | None = None,
) -> None:
    for lib in registry["libraries"]:
        if lib["id"] == lib_id:
            lib["status"] = status
            lib["error"] = error
            if status == "completed":
                lib["last_generated"] = datetime.now(timezone.utc).isoformat()

    # Recalculate meta counters
    statuses = [l["status"] for l in registry["libraries"]]
    registry["meta"]["completed"]   = statuses.count("completed")
    registry["meta"]["in_progress"] = statuses.count("in_progress")
    registry["meta"]["pending"]     = statuses.count("pending")
    registry["meta"]["last_run"]    = datetime.now(timezone.utc).isoformat()

    save_registry(registry)


# ---------------------------------------------------------------------------
# OUTPUT HELPERS
# ---------------------------------------------------------------------------

def save_output(lib: dict, data: dict) -> None:
    output_path = OUTPUT_DIR / lib["output_file"].replace("output/", "")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    log.info(f"  Saved → {output_path}")


def parse_json_response(raw: str) -> dict:
    """
    Limpia la respuesta de Groq y parsea el JSON.
    Groq a veces devuelve markdown fences aunque se le pida que no.
    """
    text = raw.strip()
    # Eliminar posibles code fences
    if text.startswith("```"):
        lines = text.split("\n")
        # Eliminar primera y última línea si son fences
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines)
    return json.loads(text)


# ---------------------------------------------------------------------------
# GROQ CALL
# ---------------------------------------------------------------------------

def generate_library_doc(client: Groq, lib: dict) -> dict:
    log.info(f"  Calling Groq for: {lib['name']} ...")
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": build_user_prompt(lib)},
        ],
        temperature=0.2,
        max_tokens=8000,
    )
    raw = response.choices[0].message.content
    return parse_json_response(raw)


# ---------------------------------------------------------------------------
# MAIN LOOP
# ---------------------------------------------------------------------------

def run(only_tier: int | None = None, only_id: str | None = None) -> None:
    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY environment variable is not set")

    client   = Groq(api_key=GROQ_API_KEY)
    registry = load_registry()

    # Filtrar librerías a procesar
    libraries = registry["libraries"]

    if only_id:
        libraries = [l for l in libraries if l["id"] == only_id]
    elif only_tier:
        libraries = [l for l in libraries if l["tier"] == only_tier]

    # Solo las pendientes o con error previo
    to_process = [
        l for l in libraries
        if l["status"] in ("pending", "error")
    ]

    log.info(f"Starting generation — {len(to_process)} libraries to process")
    log.info(f"Model: {MODEL}")
    log.info("-" * 60)

    success = 0
    errors  = 0

    for i, lib in enumerate(to_process, 1):
        log.info(f"[{i}/{len(to_process)}] {lib['name']} (tier {lib['tier']}, {lib['ecosystem']})")

        # Marcar como in_progress
        update_library_status(registry, lib["id"], "in_progress")

        try:
            doc = generate_library_doc(client, lib)
            save_output(lib, doc)
            update_library_status(registry, lib["id"], "completed")
            success += 1
            log.info(f"  ✓ Completed")

        except json.JSONDecodeError as e:
            msg = f"JSON parse error: {e}"
            log.error(f"  ✗ {msg}")
            update_library_status(registry, lib["id"], "error", msg)
            errors += 1

        except Exception as e:
            msg = str(e)
            log.error(f"  ✗ Error: {msg}")
            update_library_status(registry, lib["id"], "error", msg)
            errors += 1

        # Delay para respetar rate limits
        if i < len(to_process):
            log.info(f"  Waiting {DELAY_BETWEEN_CALLS}s ...")
            time.sleep(DELAY_BETWEEN_CALLS)

    log.info("-" * 60)
    log.info(f"Done. Success: {success} | Errors: {errors}")


# ---------------------------------------------------------------------------
# ENTRY POINT
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Library documentation generator using Groq")
    parser.add_argument("--tier",  type=int,  help="Only process libraries of this tier (1, 2 or 3)")
    parser.add_argument("--id",    type=str,  help="Only process a specific library by id (e.g. expo)")
    parser.add_argument("--all",   action="store_true", help="Process all pending libraries")
    args = parser.parse_args()

    if not args.tier and not args.id and not args.all:
        parser.print_help()
    else:
        run(only_tier=args.tier, only_id=args.id)
