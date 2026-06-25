"""
===========================================================================
 NUTRITION COACH -- A Beginner's LangChain Single-Agent Project
===========================================================================

 WHAT THIS PROJECT TEACHES YOU:
   1. How LangChain works (chains, prompts, LLMs, tools, agents)
   2. How to build a SINGLE AGENT that uses tools
   3. How to connect LangChain to OpenAI
   4. How prompt templates shape LLM output
   5. How an agent "thinks" using a tool-calling loop

 HOW LANGCHAIN WORKS (the big picture):
   LangChain is a framework that makes it easy to build LLM-powered apps.

     [User Input] --> [Prompt Template] --> [LLM (GPT)] --> [Output]

   - Prompt Template : A reusable template with placeholders (like a form)
   - LLM            : The AI model that generates text (OpenAI GPT)
   - Output         : The generated response

 WHAT IS AN AGENT?
   An agent is an LLM that can USE TOOLS and DECIDE what to do next.
   Unlike a simple chain (input -> LLM -> output), an agent can:
     1. Think about what it needs to do
     2. Pick a tool to use
     3. Use the tool and see the result
     4. Decide if it needs more steps or if it's done

   This is the tool-calling loop:
     THINK -> ACT -> OBSERVE -> THINK -> ... -> FINAL ANSWER

 HOW THIS PROJECT FLOWS:
   1. User provides dietary goal, restrictions, and daily calorie target
   2. Agent calls analyze_nutrition_needs tool -> creates a nutrition profile
   3. Agent calls create_meal_plan tool     -> builds a balanced weekly meal plan
   4. Agent returns the final meal plan to the user

 KEY LANGCHAIN COMPONENTS USED:
   - ChatOpenAI      : LLM wrapper that sends prompts to OpenAI's GPT API
   - PromptTemplate  : Template with {placeholders} filled before sending to LLM
   - @tool decorator : Turns a Python function into a tool the agent can call
   - create_agent    : Wires LLM + tools + system prompt into a runnable agent

 SETUP:
   1. pip install -r requirements.txt
   2. Copy .env.example to .env and add your OpenAI API key
   3. python meal_and_nutrition_coach.py

 This script builds a 7-day meal planner from a user's nutrition goals.
===========================================================================
"""

import logging
import sys
import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langchain.agents import create_agent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("NutritionCoach")

logger.info("Starting Nutrition Coach Agent...")

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
if not api_key or api_key.startswith("sk-your"):
    logger.error("OPENAI_API_KEY not set! Copy .env.example to .env and add your key.")
    sys.exit(1)

logger.info("API key loaded successfully")
logger.info("All LangChain components imported")
logger.info("Initializing the LLM (OpenAI GPT)...")

llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0.7,
    verbose=True,
)

logger.info("LLM initialized: model=gpt-4.1-mini, temperature=0.7")
logger.info("Defining agent tools...")


@tool
def analyze_nutrition_needs(
    dietary_goal: str,
    restrictions: str,
    daily_calorie_target: int,
) -> str:
    """
    Determines a nutrition profile from a user's goal, restrictions,
    and daily calorie target.

    Returns a structured profile with:
      - daily calories
      - macronutrient split (protein/carbs/fats)
      - per-meal calorie distribution
      - key foods to prioritise and avoid
    """
    logger.info(
        f"[Tool: analyze_nutrition_needs] goal={dietary_goal}, restrictions={restrictions}, calories={daily_calorie_target}"
    )

    nutrition_prompt = PromptTemplate(
        input_variables=["dietary_goal", "restrictions", "daily_calorie_target"],
        template="""You are a knowledgeable nutrition coach.

        A user has shared the following information:
        - Dietary goal: {dietary_goal}
        - Restrictions: {restrictions}
        - Daily calorie target: {daily_calorie_target}

        Analyze these details and create a nutrition profile that includes:
        1. Confirmed daily calorie target
        2. Macronutrient split with percentages and approximate grams for protein, carbs, and fats
        3. Per-meal calorie distribution for breakfast, lunch, dinner, and snacks
        4. Key foods to prioritise and foods or ingredients to avoid
        5. Practical notes for meeting the user's goal within their restrictions

        Return a clear, structured plain-text nutrition profile.
        Do not build the meal plan yet.""",
    )

    formatted_prompt = nutrition_prompt.format(
        dietary_goal=dietary_goal,
        restrictions=restrictions,
        daily_calorie_target=daily_calorie_target,
    )
    logger.info("[Tool: analyze_nutrition_needs] Sending prompt to LLM...")

    response = llm.invoke(formatted_prompt)

    logger.info("[Tool: analyze_nutrition_needs] Nutrition profile created")
    return response.content


@tool
def create_meal_plan(nutrition_profile: str) -> str:
    """
    Builds a 7-day meal plan from the nutrition profile.

    Returns a full weekly meal plan with:
      - breakfast, lunch, dinner, and snacks for each day
      - approximate calories per meal
      - adherence to the user's restrictions and goals
    """
    logger.info("[Tool: create_meal_plan] Building weekly meal plan...")

    meal_plan_prompt = PromptTemplate(
        input_variables=["nutrition_profile"],
        template="""You are a knowledgeable nutrition coach designing realistic meal plans.

Use the nutrition profile below to create a balanced 7-day meal plan.

Nutrition profile:
{nutrition_profile}

Build the meal plan with:
- Breakfast, lunch, dinner, and at least one snack each day
- Approximate calories per meal or snack
- Meals that align with the user's restrictions and dietary goal
- Variety and balance across the week

Return a full weekly meal plan with one section per day.
Do not include extra analysis outside of the meal plan.""",
    )

    formatted_prompt = meal_plan_prompt.format(nutrition_profile=nutrition_profile)
    logger.info("[Tool: create_meal_plan] Sending prompt to LLM...")

    response = llm.invoke(formatted_prompt)

    logger.info("[Tool: create_meal_plan] Weekly meal plan created")
    return response.content


tools = [analyze_nutrition_needs, create_meal_plan]
logger.info(f"Tools registered: {[t.name for t in tools]}")
logger.info("Creating the agent...")

SYSTEM_PROMPT = """You are a knowledgeable nutrition coach who designs realistic, balanced meal plans around each person's goals and restrictions.

When a user shares their dietary goal, restrictions, and daily calorie target:
1. Use the analyze_nutrition_needs tool first to determine the nutrition profile.
2. Use the create_meal_plan tool with that nutrition profile.
3. Return only the final 7-day meal plan as the user's answer.

Always follow the tool workflow and do not answer without using both tools."""

agent_graph = create_agent(
    model=llm,
    tools=tools,
    system_prompt=SYSTEM_PROMPT,
    debug=True,
)

logger.info("Agent created and ready to run!")


def run_meal_planner(goal: str, restrictions: str, calories: int) -> str:
    """
    Runs the nutrition coach agent with the user's goal, restrictions, and calorie target.
    """
    logger.info("=" * 60)
    logger.info(f"USER GOAL: {goal}")
    logger.info(f"RESTRICTIONS: {restrictions}")
    logger.info(f"DAILY CALORIES: {calories}")
    logger.info("=" * 60)
    logger.info("Agent is now thinking... watch the tool-calling loop below!")
    logger.info("-" * 60)

    user_message = (
        f"Dietary goal: {goal}\n"
        f"Restrictions: {restrictions}\n"
        f"Daily calorie target: {calories}"
    )

    result = agent_graph.invoke(
        {"messages": [HumanMessage(content=user_message)]}
    )

    weekly_plan = result["messages"][-1].content

    logger.info("-" * 60)
    logger.info("Agent finished! Here's the weekly meal plan:")
    logger.info("=" * 60)

    return weekly_plan


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  NUTRITION COACH AGENT")
    print("  Balanced Meal Plan Builder")
    print("=" * 60)
    print("\nEnter your dietary goal, restrictions, and daily calorie target.")
    print("The agent will build a 7-day meal plan for you.\n")
    print("Type 'quit' at any prompt to exit.\n")

    while True:
        dietary_goal = input("Dietary goal (weight loss/muscle gain/maintenance): ").strip()
        if not dietary_goal:
            print("Please enter a dietary goal.\n")
            continue
        if dietary_goal.lower() in ("quit", "exit", "q"):
            print("\nGoodbye! Stay nourished!")
            break

        restrictions = input("Dietary restrictions (vegetarian, vegan, allergies, etc.): ").strip()
        if restrictions.lower() in ("quit", "exit", "q"):
            print("\nGoodbye! Stay nourished!")
            break

        calories_input = input("Daily calorie target (number): ").strip()
        if calories_input.lower() in ("quit", "exit", "q"):
            print("\nGoodbye! Stay nourished!")
            break

        try:
            daily_calories = int(calories_input)
        except ValueError:
            print("Please enter a valid number for daily calories.\n")
            continue

        try:
            meal_plan = run_meal_planner(dietary_goal, restrictions, daily_calories)

            print("\n" + "=" * 60)
            print("YOUR 7-DAY MEAL PLAN:")
            print("=" * 60)
            print(meal_plan)
            print("=" * 60 + "\n")

        except Exception as e:
            logger.error(f"Something went wrong: {e}")
            print(f"\nError: {e}")
            print("Please check your API key and try again.\n")