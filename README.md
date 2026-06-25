# Nutrition Coach - LangChain Single Agent Project

A beginner-friendly project that teaches you how to build a **single agent** using **LangChain + OpenAI**. The agent takes a user's dietary goal, restrictions, and daily calorie target, then creates a balanced weekly meal plan.

## What You'll Learn

- How LangChain works (LLMs, prompts, tools, agents)
- How to create tools using the `@tool` decorator
- How an agent decides which tools to call and in what order
- How `PromptTemplate` shapes LLM output
- How the agent's tool-calling loop works (think -> act -> observe -> repeat)

## How It Works

```
User's dietary goal + restrictions + calorie target
       |
       v
  [Agent thinks: "I need to analyze nutrition needs first"]
       |
       v
  [Tool: analyze_nutrition_needs] --> creates a nutrition profile
       |
       v
  [Agent thinks: "Now I should build the weekly meal plan"]
       |
       v
  [Tool: create_meal_plan] --> creates a 7-day meal plan
       |
       v
  Final weekly meal plan returned to user
```

## Prerequisites

- Python 3.10 or higher
- An OpenAI API key ([get one here](https://platform.openai.com/api-keys))

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/NisargKadam/Langchain_sample_project.git
cd Langchain_sample_project
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

- **Windows (PowerShell):**
  ```powershell
  .venv\Scripts\Activate
  ```
- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set up your API key

Copy the example env file and add your real key:

```bash
cp .env.example .env
```

Open `.env` and replace the placeholder with your actual OpenAI API key:

```
OPENAI_API_KEY=sk-your-actual-key-here
```

## Run

```bash
python meal_and_nutrition_coach.py
```

You'll see an interactive prompt:

```
============================================================
  NUTRITION COACH AGENT
  Balanced Meal Plan Builder
============================================================

Enter your dietary goal, restrictions, and daily calorie target.
The agent will build a 7-day meal plan for you.

Type 'quit' at any prompt to exit.
```

Type your input (for example, `weight loss`, `vegetarian, no nuts`, `1800`) and the agent will generate a weekly meal plan. You'll also see logs showing the agent's reasoning and tool calls.

## Example

**Input:**
```
Dietary goal: weight loss
Restrictions: vegetarian, no gluten
Daily calorie target: 1800
```

**Output:**
```
Day 1:
- Breakfast: Greek yogurt parfait with berries and granola (400 kcal)
- Lunch: Quinoa salad with chickpeas, spinach, and cherry tomatoes (500 kcal)
- Snack: Apple slices with almond butter (200 kcal)
- Dinner: Lentil curry with brown rice and steamed broccoli (700 kcal)

Day 2:
- Breakfast: Oatmeal with banana and chopped walnuts (400 kcal)
- Lunch: Mediterranean chickpea wrap with hummus and veggies (500 kcal)
- Snack: Carrot sticks with tzatziki (150 kcal)
- Dinner: Veggie stir-fry with tofu and cauliflower rice (750 kcal)

...and so on for 7 days.
```

## Project Structure

```
.
├── meal_and_nutrition_coach.py  # Main agent code (fully commented)
├── requirements.txt            # Python dependencies
├── .env.example                # API key template
├── .gitignore                  # Keeps secrets and venv out of git
└── README.md                   # This file
```

## Tech Stack

- [LangChain](https://python.langchain.com/) - Framework for building LLM applications
- [OpenAI GPT-4o-mini](https://platform.openai.com/) - The LLM powering the agent
- [python-dotenv](https://pypi.org/project/python-dotenv/) - Environment variable management
