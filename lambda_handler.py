import base64
import json
import os
from typing import Any, Dict, Optional

from audio_agent import AudioAgent

_AGENT_INSTANCE: Optional[AudioAgent] = None


def _ensure_agent() -> AudioAgent:
    """Initializes the shared AudioAgent instance for the Lambda runtime."""
    global _AGENT_INSTANCE

    if _AGENT_INSTANCE is not None:
        return _AGENT_INSTANCE

    audio_s3_uri = os.getenv("AUDIO_S3_URI")
    if not audio_s3_uri:
        raise ValueError("Environment variable 'AUDIO_S3_URI' is required.")

    # Optional override for where the transcript should be cached locally.
    transcript_path = os.getenv("TRANSCRIPT_LOCAL_PATH")
    if transcript_path:
        directory = os.path.dirname(transcript_path)
        if directory:
            os.makedirs(directory, exist_ok=True)

    agent = AudioAgent(audio_s3_uri=audio_s3_uri)
    agent.analyze_audio()
    _AGENT_INSTANCE = agent
    return agent


def _decode_body(body: str, is_base64: bool) -> str:
    if not body:
        return ""
    if is_base64:
        return base64.b64decode(body).decode("utf-8")
    return body


def _extract_question(event: Dict[str, Any]) -> Optional[str]:
    if not isinstance(event, dict):
        return None

    # Direct invocation payload support: {"question": "..."}
    question = event.get("question")
    if isinstance(question, str) and question.strip():
        return question.strip()

    # API Gateway / Lambda Function URL payloads
    body = event.get("body")
    if body is not None:
        decoded_body = _decode_body(body, bool(event.get("isBase64Encoded")))
        if decoded_body:
            try:
                parsed = json.loads(decoded_body)
                if isinstance(parsed, dict):
                    for key in ("question", "input", "prompt"):
                        value = parsed.get(key)
                        if isinstance(value, str) and value.strip():
                            return value.strip()
            except json.JSONDecodeError:
                if decoded_body.strip():
                    return decoded_body.strip()

    # Query string support (?question=...)
    query_params = event.get("queryStringParameters") or {}
    query_question = query_params.get("question") if isinstance(query_params, dict) else None
    if isinstance(query_question, str) and query_question.strip():
        return query_question.strip()

    return None


def _json_response(status_code: int, payload: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "statusCode": status_code,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(payload),
    }


def lambda_handler(event: Dict[str, Any], context: Any) -> Dict[str, Any]:
    """AWS Lambda entry point for answering questions about the audio transcript."""
    try:
        print(f"Received event: {json.dumps(event)[:512]}")
        question = _extract_question(event)
        if not question:
            return _json_response(400, {"error": "Missing 'question' in request payload."})

        agent = _ensure_agent()
        answer = agent.answer_question(question)
        return _json_response(200, {"answer": answer})

    except Exception as err:
        print(f"Error handling request: {err}")
        return _json_response(500, {"error": "Internal server error."})
