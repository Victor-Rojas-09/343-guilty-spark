from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableLambda

from spark_rag.config import Settings
from spark_rag.rag.chain import SparkRagChain
from spark_rag.rag.errors import (
    EmptyModelResponse,
    LLMConfigurationError,
    LLMUnavailable,
)
from spark_rag.rag.mood import Mood
from spark_rag.rag.sources import RetrievedChunk
from spark_rag.rag.structured import (
    FORMAT_INSTRUCTION,
    TOOL_NAME,
    SparkOutput,
    build_structured_generator,
    clean_model_text,
    parse_generation,
    parse_generation_details,
    parse_json_reply,
    parse_prompt_message,
    parse_tool_message,
)

JSON_REPLY = '{"reply": "Saludos, Reclamador.", "mood": "enthusiastic"}'


# --- Limpieza del texto ---------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (f"<think>analizo la petición</think>{JSON_REPLY}", JSON_REPLY),
        (f"<THINK>\nvarias\nlíneas\n</THINK>\n{JSON_REPLY}", JSON_REPLY),
        (f"razonamiento sin apertura</think>{JSON_REPLY}", JSON_REPLY),
        (f"```json\n{JSON_REPLY}\n```", JSON_REPLY),
        (f"```\n{JSON_REPLY}\n```", JSON_REPLY),
        ("Texto normal.", "Texto normal."),
    ],
)
def test_limpia_razonamiento_y_vallas(text: str, expected: str) -> None:
    assert clean_model_text(text) == expected


def test_razonamiento_truncado_no_deja_texto() -> None:
    assert clean_model_text("<think>me quedé sin tokens pensando en") == ""


# --- Extracción del JSON --------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        JSON_REPLY,
        f"Aquí tienes: {JSON_REPLY} Fin.",
        '{"reply": roto} ' + JSON_REPLY,
    ],
)
def test_extrae_el_primer_json_valido(text: str) -> None:
    assert parse_json_reply(text) == {
        "reply": "Saludos, Reclamador.",
        "mood": "enthusiastic",
    }


@pytest.mark.parametrize(
    "text",
    [
        '{"reply": "sin cerrar"',
        '{"mood": "idle"}',
        '{"reply": "   ", "mood": "idle"}',
        '["reply", "mood"]',
        "Sin JSON.",
    ],
)
def test_json_ausente_o_invalido(text: str) -> None:
    assert parse_json_reply(text) is None


# --- Modo prompt ----------------------------------------------------------


def test_modo_prompt_ignora_reasoning_content() -> None:
    message = AIMessage(
        content=f"<think>plan secreto</think>```json\n{JSON_REPLY}\n```",
        additional_kwargs={"reasoning_content": "razonamiento oculto"},
    )
    reply, mood, structured = parse_generation(parse_prompt_message(message))

    assert reply == "Saludos, Reclamador."
    assert mood is Mood.ENTHUSIASTIC
    assert structured is True
    assert "plan secreto" not in reply
    assert "razonamiento oculto" not in reply


def test_modo_prompt_ignora_partes_de_razonamiento() -> None:
    message = AIMessage(
        content=[
            {"type": "reasoning", "text": "razonamiento oculto"},
            {"type": "text", "text": JSON_REPLY},
        ]
    )
    reply, _, structured = parse_generation(parse_prompt_message(message))
    assert reply == "Saludos, Reclamador."
    assert structured is True


def test_modo_prompt_mood_invalido_no_es_estructurado() -> None:
    # Igual que en la vía de herramienta: un mood inválido no cuenta como estructurado.
    message = AIMessage(content='{"reply": "Hola.", "mood": "furioso"}')
    reply, mood, structured = parse_generation(parse_prompt_message(message))
    assert (reply, mood, structured) == ("Hola.", Mood.THINKING, False)


def test_modo_prompt_sin_json_usa_el_texto_limpio() -> None:
    message = AIMessage(content="<think>x</think>Mis protocolos no registran eso.")
    reply, mood, structured = parse_generation(parse_prompt_message(message))
    assert (reply, mood, structured) == (
        "Mis protocolos no registran eso.",
        Mood.THINKING,
        False,
    )


@pytest.mark.parametrize("content", ["", "   ", "<think>solo razonamiento</think>"])
def test_modo_prompt_texto_vacio_es_empty_model_response(content: str) -> None:
    with pytest.raises(EmptyModelResponse):
        parse_prompt_message(AIMessage(content=content))


def test_generador_prompt_anade_la_instruccion_al_ultimo_turno() -> None:
    seen: list[list[BaseMessage]] = []

    def fake_llm(messages: list[BaseMessage]) -> AIMessage:
        seen.append(messages)
        return AIMessage(content=JSON_REPLY)

    generator = build_structured_generator(RunnableLambda(fake_llm), "prompt")
    output = generator.invoke(
        [SystemMessage(content="sistema"), HumanMessage(content="pregunta")]
    )

    sent = seen[0]
    assert sent[0].content == "sistema"
    assert sent[-1].content == f"pregunta\n\n{FORMAT_INSTRUCTION}"
    assert parse_generation(output) == ("Saludos, Reclamador.", Mood.ENTHUSIASTIC, True)


# --- Modo function_calling --------------------------------------------------


def _tool_message(args: dict[str, Any], name: str = TOOL_NAME, content: str = ""):
    return AIMessage(
        content=content,
        tool_calls=[{"name": name, "args": args, "id": "call_1", "type": "tool_call"}],
    )


def test_tool_call_bien_formado() -> None:
    output = parse_tool_message(_tool_message({"reply": "Hola.", "mood": "idle"}))

    assert isinstance(output["parsed"], SparkOutput)
    assert parse_generation(output) == ("Hola.", Mood.IDLE, True)


def test_tool_call_con_mood_invalido_rescata_el_texto() -> None:
    output = parse_tool_message(_tool_message({"reply": "Hola.", "mood": "furioso"}))

    assert output["parsed"] is None
    assert parse_generation(output) == ("Hola.", Mood.THINKING, False)


def test_tool_call_de_otra_herramienta_usa_el_texto() -> None:
    message = _tool_message({"reply": "x"}, name="Otra", content=JSON_REPLY)
    reply, _, structured = parse_generation(parse_tool_message(message))
    assert (reply, structured) == ("Saludos, Reclamador.", True)


@pytest.mark.parametrize(
    "message",
    [
        AIMessage(content=""),
        _tool_message({"reply": "   ", "mood": "idle"}),
        _tool_message({"mood": "idle"}),
    ],
)
def test_sin_tool_call_util_ni_texto_es_empty_model_response(
    message: AIMessage,
) -> None:
    with pytest.raises(EmptyModelResponse):
        parse_tool_message(message)


def test_generador_function_calling_fuerza_la_herramienta() -> None:
    calls: list[dict[str, Any]] = []

    def bind_tools(tools: list[Any], **kwargs: Any) -> RunnableLambda:
        calls.append({"tools": tools, **kwargs})
        return RunnableLambda(
            lambda _: _tool_message({"reply": "Hola.", "mood": "idle"})
        )

    generator = build_structured_generator(
        SimpleNamespace(bind_tools=bind_tools), "function_calling"
    )
    output = generator.invoke([HumanMessage(content="hola")])

    assert calls == [{"tools": [SparkOutput], "tool_choice": TOOL_NAME}]
    assert parse_generation(output) == ("Hola.", Mood.IDLE, True)


def test_peticion_function_calling_sin_parallel_tool_calls() -> None:
    from spark_rag.rag.llm import build_chat_model

    model = build_chat_model(
        Settings(
            _env_file=None,
            llm_provider="openai_compat",
            openai_compat_api_key="nvapi-FAKEFAKEFAKEFAKE",
            openai_compat_chat_model="modelo-falso",
        )
    )
    bound = build_structured_generator(model, "function_calling").first
    payload = model._get_request_payload([HumanMessage(content="hola")], **bound.kwargs)

    # Misma petición que la prueba de humo: herramienta forzada, nada más.
    assert payload["tool_choice"] == {
        "type": "function",
        "function": {"name": TOOL_NAME},
    }
    assert [tool["function"]["name"] for tool in payload["tools"]] == [TOOL_NAME]
    assert "parallel_tool_calls" not in payload


def test_modo_no_soportado() -> None:
    with pytest.raises(LLMConfigurationError, match="no está soportado"):
        build_structured_generator(RunnableLambda(lambda _: None), "json_mode")


# --- Integración con la cadena ------------------------------------------------


CHUNK = RetrievedChunk(
    content="Chakas fue un humano de Erde-Tyrene.",
    similarity=0.8,
    metadata={"source": "history/dossier.pdf", "category": "history", "page": 3},
)


def _chain_with(content: str) -> SparkRagChain:
    generator = build_structured_generator(
        RunnableLambda(lambda _: AIMessage(content=content)), "prompt"
    )
    return SparkRagChain(retrieve=lambda _: [CHUNK], generator=generator)


def test_cadena_con_modo_prompt() -> None:
    result = _chain_with(f"<think>x</think>{JSON_REPLY}").invoke("¿Quién eres?")
    assert (result.reply, result.mood, result.structured) == (
        "Saludos, Reclamador.",
        Mood.ENTHUSIASTIC,
        True,
    )


def test_cadena_respuesta_vacia_es_llm_unavailable() -> None:
    with pytest.raises(LLMUnavailable):
        _chain_with("<think>sin tokens").invoke("¿Quién eres?")


# --- Mood en bruto ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_mood", "mood", "structured", "mood_raw", "corrected"),
    [
        ("enthusiastic", Mood.ENTHUSIASTIC, True, "enthusiastic", False),
        ("Thinking", Mood.THINKING, False, "Thinking", True),
        ("furioso", Mood.THINKING, False, "furioso", True),
        (None, Mood.THINKING, False, None, True),
    ],
)
def test_mood_en_bruto_por_la_via_de_herramienta(
    raw_mood: str | None,
    mood: Mood,
    structured: bool,
    mood_raw: str | None,
    corrected: bool,
) -> None:
    args: dict[str, Any] = {"reply": "Hola."}
    if raw_mood is not None:
        args["mood"] = raw_mood
    details = parse_generation_details(parse_tool_message(_tool_message(args)))

    assert (details.mood, details.structured) == (mood, structured)
    assert (details.mood_raw, details.mood_corrected) == (mood_raw, corrected)


@pytest.mark.parametrize(
    ("content", "structured", "mood_raw", "corrected"),
    [
        (JSON_REPLY, True, "enthusiastic", False),
        ('{"reply": "Hola.", "mood": " IDLE "}', False, " IDLE ", True),
        ('{"reply": "Hola.", "mood": "furioso"}', False, "furioso", True),
        ('{"reply": "Hola."}', False, None, True),
        ("Texto sin JSON.", False, None, True),
    ],
)
def test_mood_en_bruto_por_la_via_de_texto(
    content: str, structured: bool, mood_raw: str | None, corrected: bool
) -> None:
    details = parse_generation_details(parse_prompt_message(AIMessage(content=content)))

    assert details.structured is structured
    assert (details.mood_raw, details.mood_corrected) == (mood_raw, corrected)


def test_mood_de_sparkoutput_no_se_corrige() -> None:
    details = parse_generation_details(SparkOutput(reply="Hola.", mood="rampant"))
    assert (details.mood, details.mood_raw, details.mood_corrected) == (
        Mood.RAMPANT,
        "rampant",
        False,
    )


def test_mood_en_bruto_se_recorta() -> None:
    details = parse_generation_details(
        parse_tool_message(_tool_message({"reply": "Hola.", "mood": "x" * 500}))
    )
    assert details.mood_raw == "x" * 40


def test_modo_prompt_conserva_el_uso_de_tokens() -> None:
    usage = {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
    output = parse_prompt_message(AIMessage(content=JSON_REPLY, usage_metadata=usage))
    assert output["raw"].usage_metadata["output_tokens"] == 5


# --- Vía nativa: JSON escrito como texto ------------------------------------------

# Caso real (pasada del 28-11 con gemini-3.5-flash-lite, pregunta «seguimiento»).
GEMINI_FENCED_JSON = (
    "```json\n"
    "{\n"
    '  "mood": "idle",\n'
    '  "reply": "Mis registros señalan que la nave de Rion Forge y su tripulación '
    "es la Ace of Spades, Reclamador. Un nombre curioso para una embarcación "
    "destinada a surcar los confines estelares en busca de respuestas, "
    '¿no le parece?"\n'
    "}\n"
    "```"
)
GEMINI_FENCED_REPLY = (
    "Mis registros señalan que la nave de Rion Forge y su tripulación es la Ace "
    "of Spades, Reclamador. Un nombre curioso para una embarcación destinada a "
    "surcar los confines estelares en busca de respuestas, ¿no le parece?"
)


def _native_output(content: Any) -> dict[str, Any]:
    # Lo que devuelve `with_structured_output(..., include_raw=True)` cuando el
    # modelo no respeta el esquema y escribe texto.
    return {"raw": AIMessage(content=content), "parsed": None, "parsing_error": None}


def test_via_nativa_rescata_json_con_vallas() -> None:
    details = parse_generation_details(_native_output(GEMINI_FENCED_JSON))

    assert details.reply == GEMINI_FENCED_REPLY
    assert "```" not in details.reply and '"mood"' not in details.reply
    assert details.mood is Mood.IDLE
    assert details.structured is False
    assert (details.mood_raw, details.mood_corrected) == ("idle", False)


def test_via_nativa_rescata_json_en_contenido_por_partes() -> None:
    content = [{"type": "text", "text": GEMINI_FENCED_JSON}]
    details = parse_generation_details(_native_output(content))

    assert (details.reply, details.mood, details.structured) == (
        GEMINI_FENCED_REPLY,
        Mood.IDLE,
        False,
    )


@pytest.mark.parametrize(
    ("content", "mood", "mood_raw", "corrected"),
    [
        ('{"reply": "Hola.", "mood": "rampant"}', Mood.RAMPANT, "rampant", False),
        (
            '```\n{"reply": "Hola.", "mood": "furioso"}\n```',
            Mood.THINKING,
            "furioso",
            True,
        ),
        ('Texto previo. {"reply": "Hola."}', Mood.THINKING, None, True),
    ],
)
def test_via_nativa_json_sin_vallas_o_mood_invalido(
    content: str, mood: Mood, mood_raw: str | None, corrected: bool
) -> None:
    details = parse_generation_details(_native_output(content))

    assert (details.reply, details.mood, details.structured) == ("Hola.", mood, False)
    assert (details.mood_raw, details.mood_corrected) == (mood_raw, corrected)


def test_via_nativa_texto_libre_se_conserva_tal_cual() -> None:
    details = parse_generation_details(_native_output("Saludos, Reclamador."))

    assert details.reply == "Saludos, Reclamador."
    assert (details.mood, details.structured) == (Mood.THINKING, False)
    assert (details.mood_raw, details.mood_corrected) == (None, True)


def test_via_nativa_sparkoutput_sigue_siendo_estructurada() -> None:
    output = {
        "raw": AIMessage(content=""),
        "parsed": SparkOutput(reply="Hola.", mood="idle"),
        "parsing_error": None,
    }
    details = parse_generation_details(output)
    assert (details.reply, details.mood, details.structured) == (
        "Hola.",
        Mood.IDLE,
        True,
    )


def test_cadena_nativa_no_devuelve_el_json_literal() -> None:
    generator = RunnableLambda(lambda _: _native_output(GEMINI_FENCED_JSON))
    chain = SparkRagChain(retrieve=lambda _: [CHUNK], generator=generator)

    result = chain.invoke("¿Y cómo se llamaba la nave de su tripulación?")

    assert result.reply == GEMINI_FENCED_REPLY
    assert (result.mood, result.structured) == (Mood.IDLE, False)
    assert (result.mood_raw, result.mood_corrected) == ("idle", False)
