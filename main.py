import asyncio

from agents import (
    Agent,
    Runner,
    Tool,
    trace,
    output_guardrail,
    RunContextWrapper,
    GuardrailFunctionOutput,
    OutputGuardrailTripwireTriggered,
)
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field

load_dotenv()
openAi = OpenAI()


class Recipe(BaseModel):
    name: str = Field(description="Name of the recipe")
    ingredients: list[str] = Field(description="List of ingredients for the recipe")
    steps: list[str] = Field(
        description="List of steps to follow for making the recipe"
    )
    cook_time_minutes: int = Field(
        description="The cook time for the recipe in minutes"
    )


instruction = """You are a master cook and need to provide any recipe requested.
The details should include the name, ingredients (name and quantity), the steps to be followed and the cook time in minutes.
"""


class VeganCheckOutput(BaseModel):
    incompatible_ingredients: list[str] = Field(
        description="list of ingredients that are not vegan"
    )
    is_vegan: bool = Field(description="flag to indicate if all ingredients are vegan")


@output_guardrail
async def checkVegan(ctx: RunContextWrapper, agent: Agent, output: Recipe):
    guardrail_agent = Agent(
        name="Guardrail agent",
        instructions="Check if the list of ingredients passed in are vegan",
        model="gpt-5.4-mini",
        output_type=VeganCheckOutput,
    )
    result = await Runner.run(guardrail_agent, "".join(output.ingredients))
    print(result.final_output)
    return GuardrailFunctionOutput(
        result.final_output.incompatible_ingredients, not result.final_output.is_vegan
    )


cook = Agent(
    name="Cook",
    instructions=instruction,
    model="gpt-5.4-mini",
    output_type=Recipe,
    output_guardrails=[checkVegan],
)


async def get_recipe():
    try:
        with trace("Get recipe"):
            result = await Runner.run(cook, "Get recipe for Chocolate cake")
        print(result.final_output)
    except OutputGuardrailTripwireTriggered as e:
        print(f"Guardrail trip triggered: {e}")


asyncio.run(get_recipe())
