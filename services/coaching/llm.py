from services.config.workout_config import PROMPT


class LLMCoach:
  def __init__(self, groq_client):
    self.client = groq_client
    self.history = []
    self.system_prompt = PROMPT

  def give_feedback(self, event, issue):
    prompt = f"Event: {event}"

    if issue:
      prompt += f"\nIssue: {issue}"

    messages = [
      {"role": "system", "content": self.system_prompt},
      *self.history[-10:],  # Keep only the last 10 messages for context
      {"role": "user", "content": prompt}
    ]

    response = self.client.chat.completions.create(
      model="openai/gpt-oss-120b",
      messages=messages,
      temperature=0.4,
      reasoning_effort="low"
    )

    text = response.choices[0].message.content.strip()
    self.history.append({"role": "assistant", "content": text})

    return text 
