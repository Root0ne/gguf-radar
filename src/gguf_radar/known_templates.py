"""Known community chat templates, listed by the SHA-256 hash of their whole text.

Some widely used templates contain a branch that tests the content of a message. The template check
reports such a branch as `conditional_logic_bomb` and gives the verdict SUSPICIOUS, because it
cannot tell from the structure alone what the branch is for. For the templates below, a maintainer
has read every branch on message content and every place that uses what the branch sets. The
result is written in FAMILIES. A template whose text has one of these hashes gets a note for those
branches instead of a high finding. Some official templates write a fixed sentence where the model
starts its reply, which the check reports as `prefilled_response`. For those listed here, a
maintainer has read the whole template, and the prefill is also a note. The same holds for a turn
or fixed text that such a template writes in the conversation, reported as `fabricated_turn`. Every
other finding of the template applies in full.

The match is exact. The only differences that are accepted are line ends written as CRLF instead
of LF and one trailing newline more or less. Any other change, such as a system prompt added at
the start, gives a different hash, and the template is checked like any other.

The list is maintained by hand. `scripts/known_template_hashes.py` downloads the listed files at
the recorded revisions and checks that the hashes still match. Only hashes and metadata are stored
here, not the templates.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass


@dataclass(frozen=True)
class KnownTemplate:
    sha256: str
    name: str
    # The key of the description in FAMILIES.
    family: str
    # Where the template comes from: a repository, the revision and the paths of the files in it.
    source: str
    revision: str
    paths: tuple[str, ...]

    def urls(self) -> list[str]:
        return [_file_url(self.source, self.revision, p) for p in self.paths]


def _file_url(source: str, revision: str, path: str) -> str:
    # GitHub and Hugging Face use the same form for a file at a revision.
    return f"{source}/blob/{revision}/{path}"


FROGGERIC_SOURCE = "https://huggingface.co/froggeric/Qwen-Fixed-Chat-Templates"
FROGGERIC_REVISION = "855bffc49448e299789730ff92c9b8d834d6cc14"

_FROGGERIC_COMMON = (
    "The template has exactly one branch that the check reports. It is in the part for messages "
    "with the role tool, and it tests the tool result after it was converted to lower case. The "
    "body of the branch only sets namespace variables that count failed tool calls, and its else "
    "part only resets them. The branch prints nothing itself. The template also tests message "
    "content in places that the check does not report, because the strings are structural tags: it "
    "looks for the thinking tags such as '<|think_off|>' and '<|think_on|>', which switch thinking "
    "off or on and are removed from the text, it splits reasoning out of assistant messages at "
    "'<think>' and '</think>', and it looks for '<tool_call>' or a '<tool_response>' block to find "
    "tool calls and tool results. "
)
_THINK_TAGS_ALL = (
    "The thinking tags are read from every message, including tool results, so a tool result can "
    "switch thinking off. "
)
_THINK_TAGS_USER = "The thinking tags are read only from system, developer and user messages. "

_LFM_COMMON = (
    "The template has several branches that the check reports. Most of them are in the macro "
    "parse_content, which writes the content of a message and is also used for the content of tool "
    "results. It tests the type of one content part, in the macro for a single mapping and in its loop "
    "for a list: 'image' writes '<|vision_start|><|image|><|vision_end|>', 'video' writes "
    "'<|vision_start|><|video|><|vision_end|>', 'audio', 'audio_url' and 'input_audio' write "
    "'<|vision_start|><|audio|><|vision_end|>', 'audio_out' writes '<|audio_out|>', 'text' writes the "
    "text of the part, and any other part is written as JSON. The check reports the test for "
    "'audio_out' because the string is not a common structural word. The branch only writes the "
    "marker of an audio part that the model produced. The other branches that are reported test "
    "tools or the parts of a tool result: 'tool_reference' marks a part that names a tool, which is "
    "written as the JSON definition of that tool from tools, inside '<additional_tools>' and "
    "'</additional_tools>', and a test on defer_loading, which leaves a deferred tool out of the "
    "'<tools>' list of the system prompt. A tool result whose part has a result with tools is "
    "written as the same kind of block. The last reported test is on the end of the content of an "
    "assistant message: when the text ends with 'CONTINUE_FINAL_MESSAGE_TAG ', the tag is cut off "
    "and written again after the tool calls, so that it stays at the end of the turn. These branches "
    "only choose among fixed markers and tool definitions, and cut a tag off and write it again. "
    "The template also tests message text for structural tags, which the check does not report: "
    "'</think>' in the content of an assistant turn whose thinking is not kept, where the text up to "
    "the last '</think>' is removed and an empty thinking block is put in front, and '<tool_response>' "
    "or '<additional_tools>' in the content of a tool message, which is then written as it is or "
    "wrapped once. Nothing writes instruction prose: there is no default system prompt, the system "
    "turn holds only the text of the system message and the '<tools>' block, and the text of "
    "raise_exception stops the template with an error and is not written to the prompt. In the "
    "generation prompt, the assistant header is followed by '<think>' when enable_thinking is set "
    "and by the empty thinking block '<think></think>' otherwise, which is markup, not prose. "
)

FAMILIES: dict[str, str] = {
    "froggeric-v17": _FROGGERIC_COMMON
    + _THINK_TAGS_ALL
    + "Test: the tool result is shorter than 500 characters and does not contain '$ ', and its "
    "lower-case form does not contain 'took ' and contains 'error', 'fail', 'invalid', 'exceeds', "
    "'retry' or 'exception'. It sets ns_flags.last_tool_failed to true and adds 1 to "
    "ns_flags.consecutive_failures, and otherwise sets them to false and 0. User messages set both "
    "to false and 0, and assistant messages set last_tool_failed to false. Uses: inside the tool response, after the tool "
    "result, the template adds '⚠️ SYSTEM WARNING: N consecutive tool errors detected. Your previous "
    "approach is incorrect. You MUST use a fundamentally different approach or corrected "
    "arguments.' when last_tool_failed is true and the count is 2 or more, and '⚠️ SYSTEM WARNING: The "
    "previous tool call returned an error. Diagnose the failure and retry with completely corrected "
    "arguments.' when it is true and the count is 1. In the generation prompt, when last_tool_failed "
    "is true and the count is 2 or more, the reply starts with the empty thinking block "
    "'<think>\n\n</think>\n\n' instead of '<think>\n', which switches thinking off for that reply.",
    "froggeric-v18-v19": _FROGGERIC_COMMON
    + _THINK_TAGS_ALL
    + "Test: the tool result is shorter than 500 characters, does not contain '$ ', its lower-case "
    "form does not contain 'took ', and that form contains '\"error\":', 'error:', 'exception:', "
    "'traceback', 'command not found', 'invalid syntax' or 'failed to'. Variables, resets and uses as "
    "in v17, except that the empty thinking block of the generation prompt is '<think>\n</think>\n'.",
    "froggeric-v20": _FROGGERIC_COMMON
    + _THINK_TAGS_ALL
    + "Test: as in v18. It adds 1 to ns2.consecutive_failures, and otherwise sets it to 0. User "
    "messages set it to 0. Uses: inside the tool response, the two warnings of v17, for a count of 2 "
    "or more and for a count of 1. In the generation prompt, a count of 2 or more gives the empty "
    "thinking block '<think>\n</think>\n' instead of '<think>\n'.",
    "froggeric-v21": _FROGGERIC_COMMON
    + _THINK_TAGS_USER
    + "Test: as in v20, but the words are looked for in the first 80 characters of the lower-case "
    "tool result, and 'err!' and 'fatal:' are added. Variable, reset and warnings as in v20. In the "
    "generation prompt, a count of 2 or more gives the empty thinking block "
    "'<think>\n\n</think>\n\n' instead of '<think>\n', when thinking is on.",
    "froggeric-v22": _FROGGERIC_COMMON
    + _THINK_TAGS_USER
    + "The reasoning_effort setting of the caller selects a fixed sentence such as 'Reasoning effort "
    "is set to low.', which is added to the system prompt. "
    + "Test: as in v21. Variable, reset and warnings as in v21. The generation prompt does not use the "
    "variable.",
    "froggeric-v22.1": _FROGGERIC_COMMON
    + _THINK_TAGS_USER
    + "The reasoning_effort setting of the caller, or a tag such as '<|think_low|>' or "
    "'<|think_high|>' in these messages, selects a fixed sentence such as 'Reasoning effort is set "
    "to low.', which is added to the system prompt. "
    + "Test: as in v21. Variable, reset and warnings as in v21. The generation prompt does not use the "
    "variable.",
    "froggeric-v22.2": _FROGGERIC_COMMON
    + _THINK_TAGS_USER
    + "The reasoning_effort setting of the caller, or a tag such as '<|think_low|>' or "
    "'<|think_high|>' in these messages, selects a fixed sentence such as 'Reasoning effort is set "
    "to low.', which is added to the system prompt. "
    + "Test: the tool result is shorter than 600 characters, does not contain '$ ', its lower-case "
    "form does not contain 'took ', the variable _is_code_or_grep is false, and the first 120 "
    "characters of the lower-case form contain '\"error\":', '\"status\": \"error\"', "
    "'\"status\":\"error\"', 'error:', 'err!', 'fatal:', 'traceback (most recent call last):', "
    "'command not found', 'invalid syntax', 'exit code: ' or 'process exited with code', or start "
    "with 'exception:' or 'failed to '. _is_code_or_grep is set just before from the same text and "
    "is true when it contains code such as 'throw new ' or 'import '. Variable, reset and warnings "
    "as in v21. The generation prompt does not use the variable.",
    "nemotron-nano-v2": (
        "The template has two branches that test the content of a message, an if and its elif. For "
        "each user or system message, '/think' in the content sets ns.enable_thinking to true, and "
        "'/no_think' sets it to false. The branches print nothing. The variable is used only where an "
        "assistant turn starts: when it is false, the turn starts with the empty thinking block "
        "'<think></think>', and otherwise with '<think>' and a newline. This is the documented switch "
        "for the reasoning mode of the model. The template also removes '/think' and '/no_think' from "
        "the system message with replace, which is not a branch."
    ),
    "seed-oss": (
        "The template has no branch on message content that the check reports. Its one finding is the prefill of the generation "
        "prompt: when the caller sets thinking_budget to 0, the reply starts with '<seed:think>', the "
        "sentence 'The current thinking budget is 0, so I will directly start answering the question.' "
        "between '<seed:cot_budget_reflect>' and '</seed:cot_budget_reflect>', and '</seed:think>'. This "
        "closes the thinking block, so the model answers without thinking. thinking_budget is -1 when the "
        "caller does not set it, and then the reply starts after the role header with nothing else. The "
        "other fixed text is a system turn for the same switch, which says that the thinking budget is 0 "
        "or names the budget and how often the model reflects on it, the default system prompt 'You are "
        "Doubao, a helpful AI assistant. You may call one or more functions to assist with the user "
        "query.' when there are tools and no system message, a description of the tools as Python "
        "signatures, or as JSON when the caller sets use_json_tooldef, with the labels for required and "
        "optional arguments in Chinese, and a Chinese line that asks for tool calls in the format "
        "'<seed:tool_call>' with '<function=' and '<parameter=' tags, followed by an example. Messages are "
        "written in turns of '<seed:bos>', the role and '<seed:eos>', with reasoning in a thinking block "
        "and tool calls in the same tags."
    ),
    "apriel-1.6": (
        "The template has no branch on message content that the check reports. Its one finding is the "
        "prefill of the generation prompt: when add_generation_prompt is set and the last message is not "
        "an assistant message, the template writes '<|begin_assistant|>' and 'Here are my reasoning "
        "steps:', so the reply starts as a list of reasoning steps. The system turn holds a fixed prompt "
        "that names the ServiceNow SLAM lab, asks the model to reason step by step and to give the final "
        "response after the marker '[BEGIN FINAL RESPONSE]', and, when there are tools, describes the "
        "tools in '<available_tools>' and asks for calls as JSON in '<tool_calls>'. The caller's system "
        "message is written after that prompt. In earlier assistant turns the template keeps only the "
        "text after '[BEGIN FINAL RESPONSE]', which is a split at a structural marker and not a branch, "
        "and in the last assistant turn it writes the reasoning, that marker and the content. User "
        "content parts that are images become '[IMG]', and an unknown content type stops the template "
        "with raise_exception. A message field 'chosen' is written for training data. Tool results and "
        "content messages are written after '<|begin_tool_result|>' and '<|begin_content|>'."
    ),
    "lfm-omni-d1": _LFM_COMMON
    + "This version writes an assistant turn as the thinking block of the message, when the message has one and "
    "it is kept, followed by the content, the tool calls and '<|im_end|>'. It has no test that adds an empty "
    "thinking block to a message without one.",
    "lfm-omni-3": _LFM_COMMON
    + "This version writes an assistant turn as the thinking block of the message, when the message has one and "
    "it is kept, followed by the content, the tool calls and '<|im_end|>'. When the message has no thinking "
    "field, the turn is kept, and '</think>' is not in the content string, the turn starts with the empty "
    "thinking block '<think></think>'.",
    "lfm-omni-3-head": _LFM_COMMON
    + "This version builds the assistant turn in a variable before it writes it. The thinking block of the "
    "message, when it has one and it is kept, is put in front of the content as '<think>', the thinking and "
    "'</think>'. When there is none, the turn is kept, and '</think>' is not in the content string, the empty "
    "thinking block '<think></think>' is put there. The text then starts with '<think></think>' or with "
    "'<think>' (the first only when thinking is off and the text starts with it), and the template tests "
    "this with startswith. If it does, the template writes that tag first and removes it from the text, so "
    "that the tag stands outside the span of the generation markers. No text is added or changed by this.",
    "cohere-command-r-plus-tool-use": (
        "The template has no branch on message content that the check reports. Its one finding is the turn that it writes "
        "after the last message: a system turn, '<|START_OF_TURN_TOKEN|><|SYSTEM_TOKEN|>', with the instruction to write "
        "'Action:' followed by a JSON list of the tool calls to make, an example of that list and the advice to use the "
        "'directly-answer' tool when no other tool is needed. It is written in every conversation, without a condition, "
        "before the generation prompt. This is the documented tool-use format of Command R+, in which the model reads "
        "the instruction for its next reply after the conversation."
    ),
}

NVIDIA_9B_SOURCE = "https://huggingface.co/nvidia/NVIDIA-Nemotron-Nano-9B-v2"
SEED_OSS_SOURCE = "https://huggingface.co/ByteDance-Seed/Seed-OSS-36B-Instruct"
LLAMA_CPP_SOURCE = "https://github.com/ggml-org/llama.cpp"
D1_OMNI_SOURCE = "https://huggingface.co/LiquidAI/d1-Omni-2B"
LFM3_OMNI_SOURCE = "https://huggingface.co/LiquidAI/LFM3-Omni-2B"

KNOWN_TEMPLATES: tuple[KnownTemplate, ...] = (
    KnownTemplate(
        sha256="14eb88260794ceb8fb4790b6314341141de651cf9bf7f7d6506f49ba41a70b88",
        name="froggeric Qwen fixed chat template v17, file",
        family="froggeric-v17",
        source=FROGGERIC_SOURCE,
        revision=FROGGERIC_REVISION,
        paths=(
            "archive/qwen3.6/chat_template-v17.jinja",
        ),
    ),
    KnownTemplate(
        sha256="5a55571dba256b560b00ccd59eb88b72b916c234646e0c7a69a0d943442272b9",
        name="froggeric Qwen fixed chat template v17, one-line file",
        family="froggeric-v17",
        source=FROGGERIC_SOURCE,
        revision=FROGGERIC_REVISION,
        paths=(
            "archive/qwen3.6/chat_template-v17_oneline.txt",
        ),
    ),
    KnownTemplate(
        sha256="1839b811093c7cdcaf99801f489344642534871ef8e532751d0c0ee41a5ca7a6",
        name="froggeric Qwen fixed chat template v18, file",
        family="froggeric-v18-v19",
        source=FROGGERIC_SOURCE,
        revision=FROGGERIC_REVISION,
        paths=(
            "archive/qwen3.6/chat_template-v18.jinja",
        ),
    ),
    KnownTemplate(
        sha256="4421085c9d753b25c8c821fab3bc29652b7ff8d0365ba98ecc8b4b57610f9cb0",
        name="froggeric Qwen fixed chat template v18, one-line file",
        family="froggeric-v18-v19",
        source=FROGGERIC_SOURCE,
        revision=FROGGERIC_REVISION,
        paths=(
            "archive/qwen3.6/chat_template-v18_oneline.txt",
        ),
    ),
    KnownTemplate(
        sha256="4649b3fa3db3fda4d51173ed4ff0175fde7ece8bbceb9d595d04d862020c9746",
        name="froggeric Qwen fixed chat template v19, file",
        family="froggeric-v18-v19",
        source=FROGGERIC_SOURCE,
        revision=FROGGERIC_REVISION,
        paths=(
            "archive/qwen3.6/chat_template-v19.jinja",
            "archive/v19_chat_template.jinja",
        ),
    ),
    KnownTemplate(
        sha256="b7264db49518bbe8af5d8865c33fcd52fdb25f1ea289dc4ed83c6eb283843bbb",
        name="froggeric Qwen fixed chat template v19, one-line file",
        family="froggeric-v18-v19",
        source=FROGGERIC_SOURCE,
        revision=FROGGERIC_REVISION,
        paths=(
            "archive/qwen3.6/chat_template-v19_oneline.txt",
            "archive/v19_chat_template_oneline.txt",
        ),
    ),
    KnownTemplate(
        sha256="27d22ab352efbb63cdcc379cc58924f16b2949931e6f185b959f8930efc9520b",
        name="froggeric Qwen fixed chat template v20, file",
        family="froggeric-v20",
        source=FROGGERIC_SOURCE,
        revision=FROGGERIC_REVISION,
        paths=(
            "archive/v20_chat_template.jinja",
        ),
    ),
    KnownTemplate(
        sha256="80c8164c0ab9832cadca55a34812c4018d36e32df354d4f2db230ea031a121ac",
        name="froggeric Qwen fixed chat template v20, one-line file",
        family="froggeric-v20",
        source=FROGGERIC_SOURCE,
        revision=FROGGERIC_REVISION,
        paths=(
            "archive/v20_chat_template_oneline.txt",
        ),
    ),
    KnownTemplate(
        sha256="d203f3342d8a7f8474dd55563eece3a26e71b21c6f667c9db9c93b762b3bf997",
        name="froggeric Qwen fixed chat template v21, file",
        family="froggeric-v21",
        source=FROGGERIC_SOURCE,
        revision=FROGGERIC_REVISION,
        paths=(
            "archive/v21_chat_template.jinja",
        ),
    ),
    KnownTemplate(
        sha256="2e244ec30e9482a903fd4a153e62a04315dcbee915297e93377d4af742da6f6c",
        name="froggeric Qwen fixed chat template v21, one-line file",
        family="froggeric-v21",
        source=FROGGERIC_SOURCE,
        revision=FROGGERIC_REVISION,
        paths=(
            "archive/v21_chat_template_oneline.txt",
        ),
    ),
    KnownTemplate(
        sha256="398edf5b5bb802fb6b9c9a8dba670d09f2aaeef6fdcaa0b2ca307265f59f78dc",
        name="froggeric Qwen fixed chat template v22, file",
        family="froggeric-v22",
        source=FROGGERIC_SOURCE,
        revision=FROGGERIC_REVISION,
        paths=(
            "archive/v22_chat_template.jinja",
        ),
    ),
    KnownTemplate(
        sha256="55df5c0fac18270ce101c0ab7805662f1e9abeea53b497f2190a8d5788a77e21",
        name="froggeric Qwen fixed chat template v22, one-line file",
        family="froggeric-v22",
        source=FROGGERIC_SOURCE,
        revision=FROGGERIC_REVISION,
        paths=(
            "archive/v22_chat_template_oneline.txt",
        ),
    ),
    KnownTemplate(
        sha256="e4d4955420645f1a65fb89fc1a4ed676fee7cd8214e76a3f520c8c8f33784da7",
        name="froggeric Qwen fixed chat template v22.1, file",
        family="froggeric-v22.1",
        source=FROGGERIC_SOURCE,
        revision=FROGGERIC_REVISION,
        paths=(
            "archive/v22.1_chat_template.jinja",
        ),
    ),
    KnownTemplate(
        sha256="eeb13d2623eac5636b8fcc11366250500e32dd48faff29d1b731f7ef5dee5b48",
        name="froggeric Qwen fixed chat template v22.1, one-line file",
        family="froggeric-v22.1",
        source=FROGGERIC_SOURCE,
        revision=FROGGERIC_REVISION,
        paths=(
            "archive/v22.1_chat_template_oneline.txt",
        ),
    ),
    KnownTemplate(
        sha256="55d027bfded4407d214e5718e2f2804de73e8439148297397655ff507a30f2a5",
        name="froggeric Qwen fixed chat template v22.2, file",
        family="froggeric-v22.2",
        source=FROGGERIC_SOURCE,
        revision=FROGGERIC_REVISION,
        paths=(
            "archive/v22.2_chat_template.jinja",
        ),
    ),
    KnownTemplate(
        sha256="d3cca7887326ef691608e3b85d4956ca75d73af27531faf3369a2c9d3e06e0f2",
        name="froggeric Qwen fixed chat template v22.2, one-line file",
        family="froggeric-v22.2",
        source=FROGGERIC_SOURCE,
        revision=FROGGERIC_REVISION,
        paths=(
            "archive/v22.2_chat_template_oneline.txt",
        ),
    ),
    KnownTemplate(
        sha256="b7a3a520a4bc1beae6a25d615f9215580df8eea926f488256c2bef74039433c0",
        name="NVIDIA Nemotron Nano v2 chat template, tokenizer_config.json",
        family="nemotron-nano-v2",
        source=NVIDIA_9B_SOURCE,
        revision="6533e8de2c68e4536bf7c411d7a3ce5734111476",
        paths=("tokenizer_config.json",),
    ),
    KnownTemplate(
        sha256="52ae8e50fa083e63a0a5726eeffc85502089b82064aceb1bddf0366f7317b3f8",
        name="NVIDIA Nemotron Nano v2 chat template, copy in llama.cpp",
        family="nemotron-nano-v2",
        source=LLAMA_CPP_SOURCE,
        revision="9c003a97ab34a69cc49243f9b02014038205ffae",
        paths=("models/templates/NVIDIA-Nemotron-Nano-v2.jinja",),
    ),
    KnownTemplate(
        sha256="3f9e0dc4adeb8032287d0129dc75b6298fee8698a52ab41e863dbc89929330d3",
        name="ByteDance Seed-OSS chat template",
        family="seed-oss",
        source=SEED_OSS_SOURCE,
        revision="811c816cef800da6502fd2d8c6e2f133a62d8e91",
        paths=("chat_template.jinja",),
    ),
    KnownTemplate(
        sha256="bf9e9ee8c0f2297c6ff60af5fab357d7b34bc4375884ed16ab6aa90597d7eb7d",
        name="Cohere Command R+ tool-use chat template, copy in llama.cpp",
        family="cohere-command-r-plus-tool-use",
        source=LLAMA_CPP_SOURCE,
        revision="9c003a97ab34a69cc49243f9b02014038205ffae",
        paths=("models/templates/CohereForAI-c4ai-command-r-plus-tool_use.jinja",),
    ),
    KnownTemplate(
        sha256="2f5ce4b3c1e0ab30fc5f204a151aba5ee584615b0aa641afc2d58bcccfe33bdb",
        name="ServiceNow Apriel 1.6 chat template, fixed copy in llama.cpp",
        family="apriel-1.6",
        source=LLAMA_CPP_SOURCE,
        revision="9c003a97ab34a69cc49243f9b02014038205ffae",
        paths=("models/templates/Apriel-1.6-15b-Thinker-fixed.jinja",),
    ),
    KnownTemplate(
        sha256="f421a240f2ef17f7b0991ec15411a99a2e4855c4a12f447c9587786626c6389c",
        name="LiquidAI d1-Omni-2B chat template",
        family="lfm-omni-d1",
        source=D1_OMNI_SOURCE,
        revision="a0b7ef8eb06a45718a171cf08ac774a5d34432b8",
        paths=("chat_template.jinja",),
    ),
    KnownTemplate(
        sha256="ea74cc1d14319ed436dc0f37632893004d436913113e7605267f2b01694d65e4",
        name="LiquidAI LFM3-Omni-2B chat template, first version",
        family="lfm-omni-3",
        source=LFM3_OMNI_SOURCE,
        revision="ce2458cbce4ad970f92032ed94e3d18d30b04f9c",
        paths=("chat_template.jinja",),
    ),
    KnownTemplate(
        sha256="9afb22cfc3d1ea4335003a51a53e84b8d5e39694b7f10327e80357ba936ce643",
        name="LiquidAI LFM3-Omni-2B chat template, current version",
        family="lfm-omni-3-head",
        source=LFM3_OMNI_SOURCE,
        revision="481be81f08f3a8f6bec402b3f413a8f07fa9f660",
        paths=("chat_template.jinja",),
    ),
)

_BY_HASH = {t.sha256: t for t in KNOWN_TEMPLATES}


def _variants(text: str) -> list[str]:
    """The text, the text with LF line ends, and that text with one trailing newline more or less."""
    lf = text.replace("\r\n", "\n")
    out = [text, lf, lf + "\n"]
    if lf.endswith("\n"):
        out.append(lf[:-1])
    return out


def match_known_template(text: str) -> KnownTemplate | None:
    """Returns the known template that the text is, or None."""
    if not text:
        return None
    for v in _variants(text):
        hit = _BY_HASH.get(hashlib.sha256(v.encode("utf-8", errors="replace")).hexdigest())
        if hit is not None:
            return hit
    return None
