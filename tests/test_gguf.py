"""GGUF prompts come from the chat template stored in the file, and match what ``render`` used to hand-write.

The templates below are the ``chat_template`` strings of the published tokenizers (Qwen3-0.6B, SmolLM2-1.7B-Instruct,
Meta-Llama-3-8B-Instruct, Llama-3.2-1B-Instruct), copied verbatim, so the tests need no download and no llama.cpp.
"""

from datetime import datetime

import pytest

pytest.importorskip("jinja2")

from mikan.serve import gguf  # noqa: E402

QWEN3_TEMPLATE = r"""{%- if tools %}
    {{- '<|im_start|>system\n' }}
    {%- if messages[0].role == 'system' %}
        {{- messages[0].content + '\n\n' }}
    {%- endif %}
    {{- "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>" }}
    {%- for tool in tools %}
        {{- "\n" }}
        {{- tool | tojson }}
    {%- endfor %}
    {{- "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n" }}
{%- else %}
    {%- if messages[0].role == 'system' %}
        {{- '<|im_start|>system\n' + messages[0].content + '<|im_end|>\n' }}
    {%- endif %}
{%- endif %}
{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}
{%- for message in messages[::-1] %}
    {%- set index = (messages|length - 1) - loop.index0 %}
    {%- if ns.multi_step_tool and message.role == "user" and message.content is string and not(message.content.startswith('<tool_response>') and message.content.endswith('</tool_response>')) %}
        {%- set ns.multi_step_tool = false %}
        {%- set ns.last_query_index = index %}
    {%- endif %}
{%- endfor %}
{%- for message in messages %}
    {%- if message.content is string %}
        {%- set content = message.content %}
    {%- else %}
        {%- set content = '' %}
    {%- endif %}
    {%- if (message.role == "user") or (message.role == "system" and not loop.first) %}
        {{- '<|im_start|>' + message.role + '\n' + content + '<|im_end|>' + '\n' }}
    {%- elif message.role == "assistant" %}
        {%- set reasoning_content = '' %}
        {%- if message.reasoning_content is string %}
            {%- set reasoning_content = message.reasoning_content %}
        {%- else %}
            {%- if '</think>' in content %}
                {%- set reasoning_content = content.split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n') %}
                {%- set content = content.split('</think>')[-1].lstrip('\n') %}
            {%- endif %}
        {%- endif %}
        {%- if loop.index0 > ns.last_query_index %}
            {%- if loop.last or (not loop.last and reasoning_content) %}
                {{- '<|im_start|>' + message.role + '\n<think>\n' + reasoning_content.strip('\n') + '\n</think>\n\n' + content.lstrip('\n') }}
            {%- else %}
                {{- '<|im_start|>' + message.role + '\n' + content }}
            {%- endif %}
        {%- else %}
            {{- '<|im_start|>' + message.role + '\n' + content }}
        {%- endif %}
        {%- if message.tool_calls %}
            {%- for tool_call in message.tool_calls %}
                {%- if (loop.first and content) or (not loop.first) %}
                    {{- '\n' }}
                {%- endif %}
                {%- if tool_call.function %}
                    {%- set tool_call = tool_call.function %}
                {%- endif %}
                {{- '<tool_call>\n{"name": "' }}
                {{- tool_call.name }}
                {{- '", "arguments": ' }}
                {%- if tool_call.arguments is string %}
                    {{- tool_call.arguments }}
                {%- else %}
                    {{- tool_call.arguments | tojson }}
                {%- endif %}
                {{- '}\n</tool_call>' }}
            {%- endfor %}
        {%- endif %}
        {{- '<|im_end|>\n' }}
    {%- elif message.role == "tool" %}
        {%- if loop.first or (messages[loop.index0 - 1].role != "tool") %}
            {{- '<|im_start|>user' }}
        {%- endif %}
        {{- '\n<tool_response>\n' }}
        {{- content }}
        {{- '\n</tool_response>' }}
        {%- if loop.last or (messages[loop.index0 + 1].role != "tool") %}
            {{- '<|im_end|>\n' }}
        {%- endif %}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
    {%- if enable_thinking is defined and enable_thinking is false %}
        {{- '<think>\n\n</think>\n\n' }}
    {%- endif %}
{%- endif %}"""

SMOLLM2_TEMPLATE = r"""{% for message in messages %}{% if loop.first and messages[0]['role'] != 'system' %}{{ '<|im_start|>system
You are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>
' }}{% endif %}{{'<|im_start|>' + message['role'] + '
' + message['content'] + '<|im_end|>' + '
'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant
' }}{% endif %}"""

LLAMA3_TEMPLATE = r"""{% set loop_messages = messages %}{% for message in loop_messages %}{% set content = '<|start_header_id|>' + message['role'] + '<|end_header_id|>

'+ message['content'] | trim + '<|eot_id|>' %}{% if loop.index0 == 0 %}{% set content = bos_token + content %}{% endif %}{{ content }}{% endfor %}{% if add_generation_prompt %}{{ '<|start_header_id|>assistant<|end_header_id|>

' }}{% endif %}"""

LLAMA32_TEMPLATE = r"""{{- bos_token }}
{%- if custom_tools is defined %}
    {%- set tools = custom_tools %}
{%- endif %}
{%- if not tools_in_user_message is defined %}
    {%- set tools_in_user_message = true %}
{%- endif %}
{%- if not date_string is defined %}
    {%- if strftime_now is defined %}
        {%- set date_string = strftime_now("%d %b %Y") %}
    {%- else %}
        {%- set date_string = "26 Jul 2024" %}
    {%- endif %}
{%- endif %}
{%- if not tools is defined %}
    {%- set tools = none %}
{%- endif %}

{#- This block extracts the system message, so we can slot it into the right place. #}
{%- if messages[0]['role'] == 'system' %}
    {%- set system_message = messages[0]['content']|trim %}
    {%- set messages = messages[1:] %}
{%- else %}
    {%- set system_message = "" %}
{%- endif %}

{#- System message #}
{{- "<|start_header_id|>system<|end_header_id|>\n\n" }}
{%- if tools is not none %}
    {{- "Environment: ipython\n" }}
{%- endif %}
{{- "Cutting Knowledge Date: December 2023\n" }}
{{- "Today Date: " + date_string + "\n\n" }}
{%- if tools is not none and not tools_in_user_message %}
    {{- "You have access to the following functions. To call a function, please respond with JSON for a function call." }}
    {{- 'Respond in the format {"name": function name, "parameters": dictionary of argument name and its value}.' }}
    {{- "Do not use variables.\n\n" }}
    {%- for t in tools %}
        {{- t | tojson(indent=4) }}
        {{- "\n\n" }}
    {%- endfor %}
{%- endif %}
{{- system_message }}
{{- "<|eot_id|>" }}

{#- Custom tools are passed in a user message with some extra guidance #}
{%- if tools_in_user_message and not tools is none %}
    {#- Extract the first user message so we can plug it in here #}
    {%- if messages | length != 0 %}
        {%- set first_user_message = messages[0]['content']|trim %}
        {%- set messages = messages[1:] %}
    {%- else %}
        {{- raise_exception("Cannot put tools in the first user message when there's no first user message!") }}
{%- endif %}
    {{- '<|start_header_id|>user<|end_header_id|>\n\n' -}}
    {{- "Given the following functions, please respond with a JSON for a function call " }}
    {{- "with its proper arguments that best answers the given prompt.\n\n" }}
    {{- 'Respond in the format {"name": function name, "parameters": dictionary of argument name and its value}.' }}
    {{- "Do not use variables.\n\n" }}
    {%- for t in tools %}
        {{- t | tojson(indent=4) }}
        {{- "\n\n" }}
    {%- endfor %}
    {{- first_user_message + "<|eot_id|>"}}
{%- endif %}

{%- for message in messages %}
    {%- if not (message.role == 'ipython' or message.role == 'tool' or 'tool_calls' in message) %}
        {{- '<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n'+ message['content'] | trim + '<|eot_id|>' }}
    {%- elif 'tool_calls' in message %}
        {%- if not message.tool_calls|length == 1 %}
            {{- raise_exception("This model only supports single tool-calls at once!") }}
        {%- endif %}
        {%- set tool_call = message.tool_calls[0].function %}
        {{- '<|start_header_id|>assistant<|end_header_id|>\n\n' -}}
        {{- '{"name": "' + tool_call.name + '", ' }}
        {{- '"parameters": ' }}
        {{- tool_call.arguments | tojson }}
        {{- "}" }}
        {{- "<|eot_id|>" }}
    {%- elif message.role == "tool" or message.role == "ipython" %}
        {{- "<|start_header_id|>ipython<|end_header_id|>\n\n" }}
        {%- if message.content is mapping or message.content is iterable %}
            {{- message.content | tojson }}
        {%- else %}
            {{- message.content }}
        {%- endif %}
        {{- "<|eot_id|>" }}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|start_header_id|>assistant<|end_header_id|>\n\n' }}
{%- endif %}
"""

FIXED_DATE = datetime(2026, 12, 7)
SPECIALS = {
    "qwen3": ("", "<|im_end|>"),
    "smollm2": ("<|im_start|>", "<|im_end|>"),
    "llama3": ("<|begin_of_text|>", "<|eot_id|>"),
}


def chatml(system, text, think=False):
    return (f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"
            + ("<think>\n\n</think>\n\n" if think else ""))


def llama3(system, text):
    return ("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n" + system
            + "<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n" + text
            + "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")


class FakeLlama:
    """The parts of ``llama_cpp.Llama`` that ``gguf`` touches."""

    def __init__(self, template, bos="", eos="", ids=(1, 2)):
        self.metadata = {} if template is None else {"tokenizer.chat_template": template}
        self._tokens = {1: bos, 2: eos}
        self._ids = ids
        self.tokenized = []
        self.completions = []

    def token_bos(self):
        return self._ids[0]

    def token_eos(self):
        return self._ids[1]

    def detokenize(self, ids, special=False):
        assert special
        return "".join(self._tokens[i] for i in ids).encode("utf-8")

    def tokenize(self, text, add_bos=True, special=False):
        self.tokenized.append((text, add_bos, special))
        return list(text)

    def create_completion(self, prompt, **kwargs):
        self.completions.append((prompt, kwargs))
        return {"choices": [{"text": "label"}]}


def test_qwen3_template_matches_the_old_hand_written_prompt():
    out = gguf.render(QWEN3_TEMPLATE, "S", "hi", eos_token="<|im_end|>")
    assert out == chatml("S", "hi", think=True)
    assert out == ("<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n"
                   "<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_smollm2_template_matches_the_old_prompt_without_a_think_block():
    out = gguf.render(SMOLLM2_TEMPLATE, "S", "hi", bos_token="<|im_start|>", eos_token="<|im_end|>")
    assert out == chatml("S", "hi", think=False)


def test_llama3_template_writes_bos_itself():
    out = gguf.render(LLAMA3_TEMPLATE, "S", "hi", bos_token="<|begin_of_text|>", eos_token="<|eot_id|>")
    assert out == llama3("S", "hi")
    assert out.startswith("<|begin_of_text|>")


def test_llama32_template_prints_the_date_it_is_given():
    out = gguf.render(LLAMA32_TEMPLATE, "S", "hi", bos_token="<|begin_of_text|>", eos_token="<|eot_id|>",
                      now=FIXED_DATE)
    assert out == ("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\n"
                   "Today Date: 07 Dec 2026\n\nS<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nhi<|eot_id|>"
                   "<|start_header_id|>assistant<|end_header_id|>\n\n")


def test_chat_template_reads_template_and_special_tokens_from_the_file():
    llm = FakeLlama(LLAMA3_TEMPLATE, bos="<|begin_of_text|>", eos="<|eot_id|>")
    assert gguf.chat_template(llm) == {"template": LLAMA3_TEMPLATE, "bos_token": "<|begin_of_text|>",
                                       "eos_token": "<|eot_id|>"}
    no_bos = FakeLlama(QWEN3_TEMPLATE, eos="<|im_end|>", ids=(-1, 2))
    assert gguf.chat_template(no_bos)["bos_token"] == ""


@pytest.mark.parametrize("metadata_template", [None, ""])
def test_a_file_without_a_template_is_an_error_not_a_qwen_fallback(metadata_template):
    llm = FakeLlama(metadata_template)
    with pytest.raises(ValueError, match="tokenizer.chat_template"):
        gguf.chat_template(llm)
    with pytest.raises(ValueError, match="tokenizer.chat_template"):
        gguf.predict(llm, "S", ["hi"], None, 8)
    assert llm.completions == []


def test_predict_passes_tokens_without_a_second_bos():
    llm = FakeLlama(LLAMA3_TEMPLATE, bos="<|begin_of_text|>", eos="<|eot_id|>")
    out = gguf.predict(llm, "S", ["hi"], None, 8)
    assert out["preds"] == ["label"] and len(out["seconds"]) == 1
    (text, add_bos, special), = llm.tokenized
    assert text.decode() == llama3("S", "hi") and add_bos is False and special is True
    (prompt, kwargs), = llm.completions
    assert prompt == list(text) and kwargs["max_tokens"] == 8 and kwargs["temperature"] == 0.0


class FakeTokenizer:
    def __init__(self, template, reply):
        self.chat_template = template
        self.reply = reply

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kw):
        assert tokenize is False and add_generation_prompt is True
        return self.reply(messages, kw)


def test_check_render_compares_the_template_read_from_the_file_with_the_tokenizer():
    llm = FakeLlama(QWEN3_TEMPLATE, eos="<|im_end|>")
    ok = FakeTokenizer(QWEN3_TEMPLATE, lambda m, kw: (chatml(m[0]["content"], m[1]["content"], think=True)
                                                       if kw == {"enable_thinking": False} else "wrong"))
    gguf.check_render(ok, llm, "S", ["a", "b"])
    bad = FakeTokenizer(QWEN3_TEMPLATE, lambda m, kw: chatml(m[0]["content"], m[1]["content"], think=False))
    with pytest.raises(ValueError, match="prompt mismatch"):
        gguf.check_render(bad, llm, "S", ["a"])
    with pytest.raises(ValueError, match="tokenizer.chat_template"):
        gguf.check_render(ok, FakeLlama(None), "S", ["a"])


def test_template_environment_is_sandboxed_and_has_raise_exception():
    from jinja2.exceptions import SecurityError

    with pytest.raises(SecurityError):
        gguf.render("{{ ''.__class__.__mro__ }}", "S", "hi")
    with pytest.raises(ValueError, match="no system"):
        gguf.render("{{ raise_exception('no system') }}", "S", "hi")
    assert gguf.render("{% for m in messages %}{% if loop.last %}{% break %}{% endif %}{{ m.role }}\n{% endfor %}",
                       "S", "hi") == "system\n"
    assert gguf.render("{{ {'a': 'é'} | tojson }}", "S", "hi") == '{"a": "é"}'
