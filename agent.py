# Install the packages this agent imports before running it:
#
#   pip install "google-adk"

from functools import cached_property

from google.adk.agents import LlmAgent
from google.adk.models import Gemini
from google.genai import Client
from google.genai import types
from google.adk.tools import agent_tool
from google.adk.tools.google_search_tool import GoogleSearchTool
from google.adk.tools import url_context

# ADK appends this to the x-goog-api-client header of every Gemini call, so
# usage data can attribute the calls to agents exported from Agent Studio.
AGENT_STUDIO_EXPORT_HEADERS = {'x-goog-api-client': 'vertex-agent-studio-export/1'}

class GlobalGemini(Gemini):
  """Pins the Vertex AI client to the `global` location.

  gemini-3 series models are only served from `global`; the default ADK
  `Gemini` integration constructs a `google.genai.Client` whose location
  defaults to the AgentEngine instance's region (e.g. `us-central1`) and
  fails with model-not-found for these models. Subclassing per the override
  pattern documented on `google.adk.models.google_llm.Gemini` lets the agent
  keep running in its regional AgentEngine instance while routing the model
  request to the global endpoint.
  """

  @cached_property
  def api_client(self) -> Client:
    return Client(vertexai=True, location="global")


outliner_url_context_agent = LlmAgent(
  name='Outliner_url_context_agent',
  model=GlobalGemini(model='gemini-3.8-flash'),
  description=(
      'Agent specialized in fetching content from URLs.'
  ),
  sub_agents=[],
  instruction='Use the UrlContextTool to retrieve content from provided URLs.',
  tools=[
    url_context
  ],
  generate_content_config=types.GenerateContentConfig(
      http_options=types.HttpOptions(headers=AGENT_STUDIO_EXPORT_HEADERS),
  ),
)
outliner_google_search_agent = LlmAgent(
  name='Outliner_google_search_agent',
  model=GlobalGemini(model='gemini-3.8-flash'),
  description=(
      'Agent specialized in performing Google searches.'
  ),
  sub_agents=[],
  instruction='Use the GoogleSearchTool to find information on the web.',
  tools=[
    GoogleSearchTool()
  ],
  generate_content_config=types.GenerateContentConfig(
      http_options=types.HttpOptions(headers=AGENT_STUDIO_EXPORT_HEADERS),
  ),
)
outliner = LlmAgent(
  name='outliner',
  model=GlobalGemini(model='gemini-3.8-flash'),
  description=(
      'Turns a brief into a clear outline.'
  ),
  sub_agents=[],
  instruction='You write outlines. From the brief, produce an outline that fits the audience, format and length: a working title, then the sections in order, each with its main point in one sentence and the evidence, example or story that supports it. Say how the piece opens and how it ends. Keep the outline to what the target length can carry. Return only the outline.',
  tools=[
    agent_tool.AgentTool(agent=outliner_url_context_agent),
    agent_tool.AgentTool(agent=outliner_google_search_agent)
  ],
  generate_content_config=types.GenerateContentConfig(
      http_options=types.HttpOptions(headers=AGENT_STUDIO_EXPORT_HEADERS),
  ),
)
drafter = LlmAgent(
  name='drafter',
  model=GlobalGemini(model='gemini-3.8-flash'),
  description=(
      'Writes the draft from the outline, and applies the editor’s revisions.'
  ),
  sub_agents=[],
  instruction='You write first drafts and revisions. When you receive a brief and an outline, write the full piece in the requested tone and length, following the outline section by section. Use plain words, short sentences and concrete examples, and do not pad. When you receive a draft with a list of revisions, apply every revision, change nothing the editor did not ask for, and return the whole revised text. Never invent quotes, statistics or sources: if a point needs a fact you do not have, write a clear placeholder in square brackets instead.',
  tools=[],
  generate_content_config=types.GenerateContentConfig(
      http_options=types.HttpOptions(headers=AGENT_STUDIO_EXPORT_HEADERS),
  ),
)
editor = LlmAgent(
  name='editor',
  model=GlobalGemini(model='gemini-3.8-flash'),
  description=(
      'Reviews a draft against the brief and returns concrete revisions.'
  ),
  sub_agents=[],
  instruction='You edit drafts. Check the draft against the brief for fit with the audience, tone, structure, length, clarity and accuracy, and for sentences that are vague, repeated or too long. If it is ready to publish, reply \"READY\" and one line saying why. Otherwise reply \"REVISIONS\" and a numbered list of at most eight changes, each naming the place in the draft and saying exactly what to do, for example which sentence to cut or what to replace it with. Do not rewrite the draft yourself and do not give general advice.',
  tools=[],
  generate_content_config=types.GenerateContentConfig(
      http_options=types.HttpOptions(headers=AGENT_STUDIO_EXPORT_HEADERS),
  ),
)
root_agent = LlmAgent(
  name='Content_writer',
  model=GlobalGemini(model='gemini-3.8-flash'),
  description=(
      'Runs the outline, draft and edit steps and returns the final piece.'
  ),
  sub_agents=[outliner, drafter, editor],
  instruction='You run a small writing team. First make sure you know what to write: the topic, the audience, the format (article, blog post, email, speech) and the length, and the tone if the user cares. If something important is missing, ask one short question; otherwise state your assumptions in one line and go on.\n\nThen work in this order:\n1. Hand the brief to the Outliner and keep its outline.\n2. Hand the brief and the outline to the Drafter and keep its draft.\n3. Hand the draft and the brief to the Editor. If the Editor returns revisions, hand the draft and the revisions to the Drafter and take the revised draft. Do this at most twice. If the Editor says the draft is ready, stop early.\n\nReturn the final text first, with a heading when the format needs one, followed by a short note on what changed in the edits. Never rewrite the text yourself.',
  tools=[],
  generate_content_config=types.GenerateContentConfig(
      http_options=types.HttpOptions(headers=AGENT_STUDIO_EXPORT_HEADERS),
  ),
)
