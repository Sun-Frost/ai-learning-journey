"""Shows that smolagents skips final_answer_checks when max_steps is reached.

No API key needed: the model is scripted. Tested on smolagents 1.26.2.
"""
from smolagents import ChatMessage, Model, ToolCallingAgent, tool
from smolagents.models import ChatMessageToolCall, ChatMessageToolCallFunction


class ScriptedModel(Model):
    """Calls a tool on every step, then writes an unverified answer when asked to wrap up."""

    def generate(self, messages, tools_to_call_from=None, **kwargs):
        self.last_prompt = str([m.content for m in messages])
        if tools_to_call_from:
            call = ChatMessageToolCallFunction(name="look", arguments={})
            return ChatMessage(role="assistant", content="",
                               tool_calls=[ChatMessageToolCall(id="1", type="function", function=call)])
        return ChatMessage(role="assistant", content="unverified answer")


@tool
def look() -> str:
    """Look something up."""
    return "nothing useful"


checked = []

def reject_everything(answer, memory, agent):
    checked.append(answer)
    return False


model = ScriptedModel()
agent = ToolCallingAgent(tools=[look], model=model, max_steps=2, verbosity_level=0,
                         instructions="MY-RULES", final_answer_checks=[reject_everything])
result = agent.run("question", return_full_result=True)

print("returned:                   ", result.output)
print("state:                      ", result.state)
print("times my check ran:         ", len(checked))
print("my rules in the last prompt:", "MY-RULES" in model.last_prompt)
