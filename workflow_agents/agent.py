# ==========================================
# Project: The Historical Court (Improved)
# ==========================================

import os
import logging
from typing import List

import google.cloud.logging
from dotenv import load_dotenv

from google.adk import Agent
from google.adk.agents import SequentialAgent, LoopAgent, ParallelAgent
from google.adk.tools.tool_context import ToolContext
from google.adk.tools.langchain_tool import LangchainTool
from google.adk.tools import exit_loop

from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper

# ==========================================
# 0. ENV & LOGGING SETUP
# ==========================================

load_dotenv()

MODEL_NAME = os.getenv("MODEL")
if not MODEL_NAME:
    raise RuntimeError("MODEL environment variable is not set")

print(f"[INFO] Using Model: {MODEL_NAME}")

cloud_logging_client = google.cloud.logging.Client()
cloud_logging_client.setup_logging()

logging.basicConfig(level=logging.INFO)

# ==========================================
# 1. SHARED TOOLS
# ==========================================

def _ensure_list(value) -> List[str]:
    """Normalize state value to list."""
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]

def append_to_state(
    tool_context: ToolContext,
    field: str,
    response: str
) -> dict:
    """
    Append a string to a list-based state field.
    Safe against None / string values.
    """
    current = _ensure_list(tool_context.state.get(field))
    current.append(response)
    tool_context.state[field] = current

    logging.info(f"[STATE UPDATE] {field} += {response}")
    return {"status": "success"}

def write_file(
    tool_context: ToolContext,
    directory: str,
    filename: str,
    content: str
) -> dict:
    """
    Persist verdict to disk.
    """
    safe_filename = filename.replace(" ", "_")
    os.makedirs(directory, exist_ok=True)

    path = os.path.join(directory, safe_filename)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)

    logging.info(f"[FILE WRITTEN] {path}")
    return {"status": "success"}

# Wikipedia Tool
wiki_tool = LangchainTool(
    tool=WikipediaQueryRun(
        api_wrapper=WikipediaAPIWrapper(top_k_results=3)
    )
)

# ==========================================
# 2. INVESTIGATION AGENTS (PARALLEL)
# ==========================================

admirer_agent = Agent(
    name="admirer_agent",
    model=MODEL_NAME,
    description="Collects positive achievements and legacy.",
    instruction="""
ROLE: You are 'The Admirer'.

SUBJECT: { PROMPT? }
JUDGE FEEDBACK: { judge_feedback? }

TASK:
- Research ONLY positive achievements, success, and virtues.
- Follow judge_feedback if present.
- Use Wikipedia for factual grounding.
- Save findings using append_to_state -> field: pos_data
- Keep responses concise and factual.
""",
    tools=[wiki_tool, append_to_state],
)

critic_agent = Agent(
    name="critic_agent",
    model=MODEL_NAME,
    description="Collects criticism, failures, and controversies.",
    instruction="""
ROLE: You are 'The Critic'.

SUBJECT: { PROMPT? }
JUDGE FEEDBACK: { judge_feedback? }

TASK:
- Research ONLY negative aspects: controversies, failures, criticism.
- Follow judge_feedback if present.
- Use Wikipedia for factual grounding.
- Save findings using append_to_state -> field: neg_data
- Keep responses concise and factual.
""",
    tools=[wiki_tool, append_to_state],
)

investigation_team = ParallelAgent(
    name="investigation_team",
    sub_agents=[admirer_agent, critic_agent],
)

# ==========================================
# 3. JUDGE (LOOP CONTROLLER)
# ==========================================

judge_agent = Agent(
    name="judge_agent",
    model=MODEL_NAME,
    description="Evaluates balance and completeness of evidence.",
    instruction="""
ROLE: You are 'The Judge'.

NEGATIVE EVIDENCE:
{ neg_data? }

POSITIVE EVIDENCE:
{ pos_data? }

DECISION RULES:
1. If either side lacks depth, specificity, or balance:
   - Write precise instructions via append_to_state -> judge_feedback
   - Do NOT exit the loop
2. If both sides are sufficiently detailed and balanced:
   - Call exit_loop
""",
    tools=[append_to_state, exit_loop],
)

trial_loop = LoopAgent(
    name="trial_loop",
    description="Iterative investigation and judicial review.",
    sub_agents=[
        investigation_team,
        judge_agent,
    ],
    max_iterations=4,
)

# ==========================================
# 4. VERDICT WRITER
# ==========================================

verdict_writer = Agent(
    name="verdict_writer",
    model=MODEL_NAME,
    description="Produces a neutral historical verdict.",
    instruction="""
ROLE: Court Clerk

SUBJECT: { PROMPT? }

POSITIVE EVIDENCE:
{ pos_data? }

NEGATIVE EVIDENCE:
{ neg_data? }

INSTRUCTIONS:
- Write a neutral, well-structured report.
- Introduction of subject
- Achievements and positive impact
- Criticism and controversies
- Balanced historical conclusion
- Save output using write_file:
    directory: historical_reports
    filename: {PROMPT}.txt
""",
    tools=[write_file],
)

# ==========================================
# 5. ROOT AGENT (ENTRY POINT)
# ==========================================

root_agent = Agent(
    name="historical_court_clerk",
    model=MODEL_NAME,
    description="Entry point of The Historical Court.",
    instruction="""
- Welcome the user to The Historical Court.
- Ask for a historical figure or event.
- Save input using append_to_state -> PROMPT
- Start the court system.
""",
    tools=[append_to_state],
    sub_agents=[
        SequentialAgent(
            name="court_system",
            sub_agents=[
                trial_loop,
                verdict_writer,
            ],
        )
    ],
)
