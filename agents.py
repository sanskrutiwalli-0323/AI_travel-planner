import asyncio
import json
from typing import Any
import re

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.types import interrupt

from config import get_llm
from mcp_client import current_weather, forecast, list_airlines, list_airports, tavily_search
from state import TravelState
from datetime import date
from currency_converter import convert_currency

llm = get_llm()

def _llm_text(system: str, prompt: str) -> str:
    response = llm.invoke(
        [
            SystemMessage(content=system),
            HumanMessage(content=prompt),
        ]
    )
    return response.content

def _json_from_llm(text: str) -> dict:
    print("\n========== RAW LLM RESPONSE ==========")
    print(text)
    print("======================================\n")

    start = text.index("{")
    end = text.rindex("}") + 1

    json_text = text[start:end]

    print("\n========== EXTRACTED JSON ==========")
    print(json_text)
    print("====================================\n")

    return json.loads(json_text)





# with guardrail
def supervisor_agent(state: TravelState):
    query = state["user_query"]
            
    # INPUT GUARDRAIL
    guardrail_prompt = f"""
    Determine whether the following request is a valid travel planning request.

    Return only JSON in this format:

    {{
        "allowed": true,
        "reason": ""
    }}

    User request:
    {query}
    """

    guardrail_raw = _llm_text(
        "You are an input validation guardrail. Return strict JSON only.",
        guardrail_prompt,
    )

    print("\n========== GUARDRAIL RAW RESPONSE ==========")
    print(guardrail_raw)
    print("============================================\n")

    guardrail_result = _json_from_llm(guardrail_raw)

    print("\n========== GUARDRAIL PARSED RESPONSE ==========")
    print(json.dumps(guardrail_result, indent=2))
    print("================================================\n")

    if not guardrail_result.get("allowed", False):
        reason = guardrail_result.get(
            "reason",
            "Request rejected by input guardrail."
        )

        return {
            "selected_agents": [],
            "trip_constraints": {},
            "supervisor_reasoning": reason,
            "final_response": reason,
            "messages": [
                AIMessage(content=f"Guardrail blocked request: {reason}")
            ],
            "llm_calls": state.get("llm_calls", 0) + 1,
        }


    # supervisor logic is starting from here:

    prompt = f"""
You are the supervisor of a real-world multi-agent travel planning system.

Decide which specialist agents are needed for this user request.

Available agents:
- flight_agent: use when flights, airports, airlines, routes, or airfare guidance are needed
- hotel_agent: use when hotels, stays, neighborhoods, or accommodation are needed
- weather_agent: use when weather, climate, season, packing, or forecast is useful
- currency_agent: use when currency conversion is needed, especially for international trips or when the user asks about exchange rates
- budget_agent: use when budget, affordability, cost, or price constraints are mentioned
- itinerary_agent: almost always needed to produce the travel plan

Important:
- Select currency_agent when the user explicitly requests currency conversion.
- Also select it when an international trip requires comparing the user's budget currency with the destination's currency.
- Do not select it unnecessarily for ordinary domestic trips.

Return only JSON with this schema:
{{
  "selected_agents": ["flight_agent", "hotel_agent", "weather_agent", "budget_agent", "itinerary_agent"],
  "trip_constraints": {{
    "destination": "",
    "origin": "",
    "duration": "",
    "budget": "",
    "travel_style": "",
    "special_preferences": []
  }},
  "reasoning": ""
}}

User request:
{query}
"""

 
    raw = _llm_text(
        "You route work to specialist agents. Return strict JSON only.",
        prompt,
    )

    print("\n========== RAW LLM RESPONSE ==========")
    print(raw)
    print("======================================\n")

    parsed = _json_from_llm(raw)
   
    #parsed = json.loads(raw)
    
    print("\n========== PARSED JSON ==========")
    print(json.dumps(parsed, indent=2))
    print("=================================\n")
    
    '''
    At first glance they look the same, but they're not:

    raw → string returned by the LLM
    parsed → Python dictionary created from that string

    If you really want to demonstrate the difference, add:

    print(type(raw))
    print(type(parsed))
    Output:

    <class 'str'>
    <class 'dict'>
    Yes, you can get output from a string, but it's much harder and less reliable.
    '''
    
    selected = parsed["selected_agents"]    

    return {
        "selected_agents": selected,
        "trip_constraints": parsed["trip_constraints"],
        "supervisor_reasoning": parsed["reasoning"],
        "messages": [AIMessage(content="Supervisor created the agent plan.")],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }



def flight_agent(state: TravelState):
    query = state["user_query"]
    constraints = state["trip_constraints"]
    destination = constraints["destination"]

    print("\n========== FLIGHT AGENT INPUT ==========")
    print("Query:", query)
    print("Constraints:", constraints)
    print("========================================\n")

    airports = asyncio.run(list_airports(search=destination, limit=5))
    airlines = asyncio.run(list_airlines(search="", limit=5))

    print("\n========== AIRPORT MCP DATA ==========")
    print(airports)
    print("======================================\n")

    print("\n========== AIRLINE MCP DATA ==========")
    print(airlines)
    print("======================================\n")

    prompt = f"""
Create flight guidance for this trip.

User request:
{query}

Trip constraints:
{constraints}

Airport MCP data:
{str(airports)[:1500]}

Airline MCP data:
{str(airlines)[:1000]}

Include likely departure/arrival airports, relevant airlines,
estimated duration, fare range, peak season warning,
and booking advice.
"""

    result = _llm_text(
        "You are a flight planning specialist.",
        prompt,
    )

    print("\n========== FLIGHT AGENT OUTPUT ==========")
    print(result)
    print("=========================================\n")

    return {
        "flight_results": result,
        "messages": [AIMessage(content="Flight agent completed.")],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }





def hotel_agent(state: TravelState):
    constraints = state.get("trip_constraints", {})

    destination = constraints.get("destination", "")
    travel_dates = constraints.get("travel_dates", "")
    budget = constraints.get("budget", "")
    duration = constraints.get("duration", "")

    query = (
        f"Find budget-friendly hotels in {destination}. "
        f"Travel dates: {travel_dates}. "
        f"Trip duration: {duration}. "
        f"Budget: {budget}. "
        "Provide hotel names, locations, estimated nightly prices, "
        "and official booking links when available. "
        "Do not invent hotel prices or availability."
        "Return the results in a Markdown table with exactly "
        "three columns: Hotel Name, Price, and Booking Link. "
        "Keep the original hotel names, prices, and URLs from search results. "
        "Do not add explanations or extra text."
    )

    print("\n========== HOTEL AGENT INPUT ==========")
    print(query)
    print("=======================================\n")

    result = asyncio.run(tavily_search(query))

    print("\n========== HOTEL SEARCH RESULT ==========")
    print(result)
    print("=========================================\n")

    return {
        "hotel_results": str(result)[:4000],
        "messages": [AIMessage(content="Hotel agent completed.")],
    }


def weather_agent(state: TravelState):
    constraints = state["trip_constraints"]
    city = constraints["destination"]

    print("\n========== WEATHER AGENT INPUT ==========")
    print("City:", city)
    print("=========================================\n")

    weather_data = asyncio.run(current_weather(city))
    forecast_data = asyncio.run(forecast(city))

    print("\n========== CURRENT WEATHER ==========")
    print(weather_data)
    print("=====================================\n")

    print("\n========== WEATHER FORECAST ==========")
    print(forecast_data)
    print("======================================\n")

    result = f"""
Current weather:
{str(weather_data)[:1000]}

Forecast:
{str(forecast_data)[:1500]}
"""

    print("\n========== WEATHER AGENT OUTPUT ==========")
    print(result)
    print("==========================================\n")

    return {
        "weather_results": result,
        "messages": [AIMessage(content="Weather agent completed.")],
    }



def currency_agent(state: TravelState):

    query = state.get("user_query", "")
    constraints = state.get("trip_constraints", {})

    print("\n========== CURRENCY AGENT INPUT ==========")
    print("User Query:", query)
    print("Trip Constraints:", constraints)
    print("==========================================\n")

    prompt = f"""
You are a currency identification specialist for a travel planning system.

Identify whether currency conversion is required for this trip.

User request:
{query}

Trip constraints:
{constraints}

Return ONLY valid JSON in this format:

{{
    "conversion_required": true,
    "amount": 10000,
    "from_currency": "INR",
    "to_currency": "USD",
    "reason": "Brief explanation"
}}

Rules:
1. Use standard three-letter ISO currency codes.
2. If the user provides an amount, use that amount.
3. If a budget is provided, use it only when its amount and currency
   can be identified confidently.
4. For international travel, identify the likely source and
   destination currencies from the request.
5. Never invent an amount.
6. If conversion is not possible or not required, return:
   "conversion_required": false and "amount": null.
"""

    raw = _llm_text(
        "You identify currencies and conversion requirements. Return strict JSON only.",
        prompt,
    )

    try:
        parsed = _json_from_llm(raw)

        if not parsed.get("conversion_required"):
            result = "Currency conversion is not required for this request."

        else:
            amount = parsed.get("amount")
            from_currency = parsed.get("from_currency")
            to_currency = parsed.get("to_currency")

            if amount is None or not from_currency or not to_currency:
                result = "Currency conversion could not be completed because the amount or currency codes are missing."

            else:
                conversion = convert_currency(
                    amount,
                    from_currency,
                    to_currency,
                )

                result = f"""
Currency Conversion Result:

Original Amount: {conversion['original_amount']} {conversion['from_currency']}
Exchange Rate: 1 {conversion['from_currency']} = {conversion['exchange_rate']} {conversion['to_currency']}
Converted Amount: {conversion['converted_amount']} {conversion['to_currency']}
Rate Date: {conversion['rate_date']}
Source: {conversion['source']}

Reason: {parsed.get('reason', '')}
"""

    except Exception as e:
        result = f"Currency conversion failed: {str(e)}"

    print("\n========== CURRENCY AGENT OUTPUT ==========")
    print(result)
    print("===========================================\n")

    return {
        "currency_results": result,
        "messages": [AIMessage(content="Currency agent completed.")],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }





def budget_agent(state: TravelState):

    print("\n========== BUDGET AGENT INPUT ==========")
    print("Trip Constraints:")
    print(state.get("trip_constraints"))

    print("\nFlight Results:")
    print(state.get("flight_results"))

    print("\nHotel Results:")
    print(state.get("hotel_results"))

    print("\nWeather Results:")
    print(state.get("weather_results"))

    print("\nCurrency Results:")
    print(state.get("currency_results"))

    print("=========================================\n")

    prompt = f"""
Analyze whether this trip plan is realistic for the user's budget.

User request:
{state['user_query']}

Constraints:
{state.get('trip_constraints', {})}

Flight results:
{str(state.get('flight_results', ''))[:1500]}

Hotel results:
{str(state.get('hotel_results', ''))[:2000]}

Weather results:
{str(state.get('weather_results', ''))[:1000]}

Currency conversion results:
{str(state.get('currency_results', ''))[:500]}

Instructions:
1. Analyze the estimated travel expenses.
2. Consider the currency conversion results when available.
3. Clearly distinguish the user's original budget currency
   from the destination currency.
4. Do not treat converted amounts as actual expenses.
5. Do not invent exchange rates or prices.
6. If currency conversion is unavailable, mention that.

Return a concise budget assessment with:
1. Estimated cost categories.
2. Currency considerations.
3. Risk areas.
4. Money-saving suggestions.
5. Whether the plan seems feasible.
"""

    result = _llm_text(
        "You are a practical travel budget analyst.",
        prompt,
    )

    print("\n========== BUDGET AGENT OUTPUT ==========")
    print(result)
    print("=========================================\n")

    return {
        "budget_results": result,
        "messages": [AIMessage(content="Budget agent completed.")],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }






def itinerary_agent(state: TravelState):

    today = date.today().isoformat()
    constraints = state.get("trip_constraints", {})

    print("\n========== ITINERARY AGENT INPUT ==========")
    print("Today's date:", today)
    print("Trip Constraints:", constraints)
    print("Flight Results:", state.get("flight_results"))
    print("Hotel Results:", state.get("hotel_results"))
    print("Weather Results:", state.get("weather_results"))
    print("Budget Results:", state.get("budget_results"))
    print("===========================================\n")

    flight_results = str(state.get("flight_results", ""))[:1500]
    hotel_results = str(state.get("hotel_results", ""))[:2000]
    weather_results = str(state.get("weather_results", ""))[:1000]
    budget_results = str(state.get("budget_results", ""))[:1000]

    prompt = f"""
Create a clear, practical draft travel itinerary.

Today's date: {today}

User request:
{state.get('user_query', '')}

Trip constraints:
{constraints}

Flight results:
{flight_results}

Hotel results:
{hotel_results}

Weather results:
{weather_results}

Budget results:
{budget_results}

STRICT DATE RULES:
- Never generate travel dates in the past.
- Use the travel dates explicitly provided in trip constraints.
- If no travel dates are provided, do not invent dates or a travel year.
- If the provided dates are in the past, clearly state that the dates
  need to be updated and do not create a dated itinerary.
- Ensure every day matches the requested trip duration.
- Use the same travel dates throughout the entire itinerary.
- Do not invent flight schedules, hotel availability, or booking prices.

ITINERARY INSTRUCTIONS:
- Create a practical day-by-day itinerary.
- Include available flight and hotel details.
- Consider the budget and weather information.
- Avoid repeating information.
- Keep the response concise and ready for human review.
"""

    result = _llm_text(
        "You are an expert itinerary planner. Follow all date rules strictly.",
        prompt,
    )

    print("\n========== ITINERARY OUTPUT ==========")
    print(result)
    print("======================================\n")

    approval_request = f"""
Please review this draft travel plan.

{result}

Reply with approval or feedback.
"""

    return {
        "itinerary": result,
        "approval_request": approval_request,
        "messages": [
            AIMessage(content="Draft itinerary created for human review.")
        ],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


def human_approval_agent(state: TravelState):
    feedback = interrupt(
        {
            "question": "Do you approve this itinerary?",
            "draft_itinerary": state.get("itinerary", ""),
            "approval_request": state.get("approval_request", ""),
            "expected_response": {
                "approved": True,
                "feedback": "Optional feedback for revision",
            },
        }
    )

    approved = feedback["approved"]
    human_feedback = feedback["feedback"]

    return {
        "approved": approved,
        "human_feedback": human_feedback,
        "messages": [AIMessage(content="Human approval step completed.")],
    }



def final_response_agent(state: TravelState):

    print("\n========== FINAL AGENT INPUT ==========")
    print("Approved:", state.get("approved"))
    print("Feedback:", state.get("human_feedback"))
    print("=======================================\n")

    if state["approved"]:
        prompt = f"""
The human approved this draft itinerary.

Produce the final polished travel plan.

Draft itinerary:
{state['itinerary']}

Budget notes:
{state['budget_results']}
"""
    else:
        prompt = f"""
The human did not approve the draft.

Original user request:
{state['user_query']}

Draft itinerary:
{state['itinerary']}

Human feedback:
{state['human_feedback']}

Budget notes:
{state['budget_results']}
"""

    result = _llm_text(
        "You produce final user-ready travel plans.",
        prompt,
    )

    print("\n========== FINAL RESPONSE ==========")
    print(result)
    print("====================================\n")

    return {
        "final_response": result,
        "messages": [AIMessage(content=result)],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }