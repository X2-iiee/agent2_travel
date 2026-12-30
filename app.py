import os
from typing import Type, List, Optional, Dict
import requests
import streamlit as st
import folium
from streamlit_folium import st_folium
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from crewai import Agent, Task, Crew, LLM
from crewai.tools import BaseTool
from tavily import TavilyClient

load_dotenv()

# ==========================================
# TOOL 1: Destination Search Tool (Tavily)
# ==========================================
class DestinationSearchInput(BaseModel):
    query: str = Field(..., description="Search query for tourist attractions, historical places, or restaurants.")
    max_results: int = Field(default=5, description="Maximum number of search results (1 to 10).")

class DestinationSearchTool(BaseTool):
    name: str = "destination_search_tool"
    description: str = (
        "Search the web using Tavily API to find tourist attractions, historical places, "
        "restaurants, and travel information. Returns summaries and source URLs."
    )
    args_schema: Type[BaseModel] = DestinationSearchInput

    def _run(self, query: str, max_results: int = 5) -> str:
        api_key = os.getenv("TAVILY_API_KEY")
        if not api_key:
            return "Error: TAVILY_API_KEY is not set in the environment."
        try:
            client = TavilyClient(api_key=api_key)
            response = client.search(
                query=query,
                search_depth="basic",
                max_results=max(1, min(max_results, 10)),
                include_answer=True,
            )
            output_parts = []
            if response.get("answer"):
                output_parts.append(f"**Quick Summary:** {response['answer']}\n")
            results = response.get("results", [])
            if not results:
                return f"No destination results found for '{query}'."
            output_parts.append("**Top Sources & Details:**")
            for idx, item in enumerate(results, start=1):
                title = item.get("title", "Untitled")
                url = item.get("url", "")
                content = item.get("content", "").strip()
                output_parts.append(f"{idx}. **{title}**\n   - Summary: {content}\n   - Source: {url}")
            return "\n".join(output_parts)
        except Exception as e:
            return f"Error executing destination search: {str(e)}"


# ==========================================
# TOOL 2: Weather Checker Tool (Open-Meteo)
# ==========================================
WMO_WEATHER_CODES = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Depositing rime fog", 51: "Light drizzle", 53: "Moderate drizzle",
    55: "Dense drizzle", 61: "Slight rain", 63: "Moderate rain", 65: "Heavy rain",
    71: "Slight snow fall", 73: "Moderate snow fall", 75: "Heavy snow fall",
    80: "Slight rain showers", 81: "Moderate rain showers", 82: "Violent rain showers",
    95: "Thunderstorm",
}

class WeatherCheckerInput(BaseModel):
    city: str = Field(..., description="Name of the city to check weather for (e.g., 'Islamabad').")
    forecast_days: int = Field(default=3, description="Number of forecast days (1 to 7).")

class WeatherCheckerTool(BaseTool):
    name: str = "weather_checker_tool"
    description: str = (
        "Retrieve current weather and multi-day weather forecast for any city using Open-Meteo API. "
        "Provides temperature, conditions, and weather-related travel suggestions."
    )
    args_schema: Type[BaseModel] = WeatherCheckerInput

    def _run(self, city: str, forecast_days: int = 3) -> str:
        try:
            geo_resp = requests.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": city, "count": 1, "language": "en", "format": "json"},
                timeout=10,
            )
            geo_resp.raise_for_status()
            results = geo_resp.json().get("results")
            if not results:
                return f"Could not find coordinates for '{city}'."

            location = results[0]
            lat, lon = location["latitude"], location["longitude"]
            resolved_name = f"{location.get('name')}, {location.get('country', '')}".strip(", ")

            days = max(1, min(forecast_days, 7))
            weather_resp = requests.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "current": "temperature_2m,relative_humidity_2m,apparent_temperature,weather_code,wind_speed_10m",
                    "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                    "forecast_days": days,
                    "timezone": "auto",
                },
                timeout=10,
            )
            weather_resp.raise_for_status()
            w_data = weather_resp.json()

            current = w_data.get("current", {})
            c_temp = current.get("temperature_2m", "N/A")
            c_feels = current.get("apparent_temperature", "N/A")
            c_hum = current.get("relative_humidity_2m", "N/A")
            c_wind = current.get("wind_speed_10m", "N/A")
            c_desc = WMO_WEATHER_CODES.get(current.get("weather_code", -1), "Variable")

            lines = [
                f"**Weather Report for {resolved_name}**",
                f"- **Current:** {c_temp}°C (feels like {c_feels}°C), {c_desc}",
                f"- **Humidity:** {c_hum}% | **Wind:** {c_wind} km/h",
                "\n**Daily Forecast:**",
            ]

            daily = w_data.get("daily", {})
            dates = daily.get("time", [])
            t_max = daily.get("temperature_2m_max", [])
            t_min = daily.get("temperature_2m_min", [])
            p_prob = daily.get("precipitation_probability_max", [])
            codes = daily.get("weather_code", [])

            rain_expected = False
            for i in range(len(dates)):
                desc = WMO_WEATHER_CODES.get(codes[i], "Variable")
                prob = p_prob[i] if i < len(p_prob) else 0
                if prob and prob >= 40:
                    rain_expected = True
                lines.append(f"- {dates[i]}: {t_min[i]}°C – {t_max[i]}°C | {desc} | Rain chance: {prob}%")

            tips = []
            if isinstance(c_temp, (int, float)) and c_temp >= 32:
                tips.append("Carry water, sunscreen, and light clothing.")
            elif isinstance(c_temp, (int, float)) and c_temp <= 12:
                tips.append("Pack warm layers/jacket, especially for evenings.")
            if rain_expected:
                tips.append("Pack an umbrella or light rain jacket.")
            if not tips:
                tips.append("Comfortable weather for sightseeing.")

            lines.append(f"\n**Travel Suggestion:** {' '.join(tips)}")
            return "\n".join(lines)
        except Exception as e:
            return f"Error fetching weather data for '{city}': {str(e)}"


# ==========================================
# TOOL 3: Itinerary Generator (Pure Python)
# ==========================================
class ItineraryGeneratorInput(BaseModel):
    destination: str = Field(..., description="Target city or region.")
    days: int = Field(..., description="Number of days for the trip (1 to 14).")
    budget: str = Field(default="Not specified", description="Total trip budget (e.g., '25,000 PKR').")
    interests: str = Field(default="General sightseeing", description="User interests.")
    destinations_list: Optional[List[str]] = Field(default=None, description="Specific places to include.")
    modification_request: Optional[str] = Field(default=None, description="Instruction if modifying an itinerary.")

class ItineraryGeneratorTool(BaseTool):
    name: str = "itinerary_generator_tool"
    description: str = (
        "Pure-Python tool that structures multi-day travel schedules, organizes destinations, "
        "allocates estimated budget guidelines, and incorporates modifications."
    )
    args_schema: Type[BaseModel] = ItineraryGeneratorInput

    def _run(
        self,
        destination: str,
        days: int,
        budget: str = "Not specified",
        interests: str = "General sightseeing",
        destinations_list: Optional[List[str]] = None,
        modification_request: Optional[str] = None,
    ) -> str:
        num_days = max(1, min(days, 14))
        places = destinations_list or []
        day_buckets: List[List[str]] = [[] for _ in range(num_days)]
        for idx, place in enumerate(places):
            day_buckets[idx % num_days].append(place)

        lines = [
            f"### Structured Itinerary Framework: {destination} ({num_days} Days)",
            f"- **Target Budget:** {budget} *(all costs must be clearly labeled as **estimated**)*",
            f"- **Interests:** {interests}",
        ]
        if modification_request:
            lines.append(f"- **Modification Request:** {modification_request}")

        lines.append(
            "\n> **Accuracy Note:** Bookings, exact prices, and availability are NOT verified. "
            "Present all figures as estimates only.\n"
        )

        for day_num in range(1, num_days + 1):
            assigned = day_buckets[day_num - 1]
            morning = assigned[0] if len(assigned) > 0 else f"Top {interests.split(',')[0].strip()} spot in {destination}"
            afternoon = assigned[1] if len(assigned) > 1 else "Local cultural / sightseeing stop & lunch"
            evening = assigned[2] if len(assigned) > 2 else "Scenic viewpoint, market stroll, or dinner"
            lines.append(f"**Day {day_num}**")
            lines.append(f"- Morning (09:00 – 12:30): {morning}")
            lines.append(f"- Afternoon (13:00 – 17:00): {afternoon}")
            lines.append(f"- Evening (17:30 – 20:30): {evening}")
            lines.append(f"- *Estimated Daily Allocation:* Divide '{budget}' roughly across transport, food, and entry fees.\n")
        return "\n".join(lines)


# ==========================================
# CREWAI AGENT
# ==========================================
#==========================================
# CREWAI AGENT
# ==========================================
def run_travel_agent(user_message: str, chat_history: List[Dict[str, str]]) -> str:
    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        raise ValueError("GROQ_API_KEY is missing. Please add it to your Secrets/Environment variables.")

    llm = LLM(
        model="openai/openai/gpt-oss-120b",
        custom_openai=True,
        base_url="https://api.groq.com/openai/v1",
        api_key=groq_api_key,
        temperature=0.4,
    )
    tools = [DestinationSearchTool(), WeatherCheckerTool(), ItineraryGeneratorTool()]

    travel_planner_agent = Agent(
        role="Intelligent Travel Planning Assistant",
        goal=(
            "Understand user travel requests, select ONLY the appropriate tools needed, "
            "retrieve real-time information, and generate personalized, structured travel plans."
        ),
        backstory=(
            "You are TravelMate AI, an expert travel planner. You remember the ongoing conversation "
            "so users can refine plans naturally. You ALWAYS clearly label estimated costs and "
            "NEVER claim bookings, exact prices, or availability have been verified."
        ),
        llm=llm,
        tools=tools,
        verbose=True,
        allow_delegation=False,
    )

    recent_history = chat_history[-6:] if chat_history else []
    history_text = "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in recent_history)

    task = Task(
        description=(
            f"Conversation History:\n{history_text if history_text else 'None'}\n\n"
            f"Latest User Request:\n{user_message}\n\n"
            "Instructions: Call ONLY the tools relevant to this request. Include source URLs from "
            "search results when citing attractions. Label all costs as **estimated**."
        ),
        expected_output="A polished, helpful travel response grounded in actual tool outputs.",
        agent=travel_planner_agent,
    )

    crew = Crew(agents=[travel_planner_agent], tasks=[task], verbose=True)
    return str(crew.kickoff())


# ==========================================
# STREAMLIT UI
# ==========================================
st.set_page_config(page_title="TravelMate AI", page_icon="✈️", layout="wide")

st.markdown(
    """
    <style>
    .hero-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
        color: white; padding: 1.5rem 2rem; border-radius: 14px; margin-bottom: 1.25rem;
    }
    .hero-header h1 { margin: 0; font-size: 1.85rem; color: #ffffff; }
    .hero-header p { margin: 0.4rem 0 0 0; font-size: 0.98rem; color: #cbd5e1; }
    .status-pill {
        display: inline-block; padding: 0.2rem 0.65rem; border-radius: 999px;
        font-size: 0.78rem; font-weight: 600; margin-right: 0.35rem;
    }
    .pill-ok { background-color: #dcfce7; color: #166534; }
    .pill-missing { background-color: #fee2e2; color: #991b1b; }
    </style>
    """,
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "map_city" not in st.session_state:
    st.session_state.map_city = "Islamabad"

def geocode_city(city_name: str):
    try:
        resp = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city_name, "count": 1, "language": "en", "format": "json"},
            timeout=6,
        )
        data = resp.json()
        if data.get("results"):
            r = data["results"][0]
            return r["latitude"], r["longitude"], f"{r['name']}, {r.get('country', '')}"
    except Exception:
        pass
    return 33.6844, 73.0479, "Islamabad, Pakistan"

with st.sidebar:
    st.title("✈️ TravelMate AI")
    st.caption("Intelligent Travel Planning Agent")
    st.divider()

    st.subheader("🔑 API Status")
    gemini_ok = bool(os.getenv("GEMINI_API_KEY"))
    tavily_ok = bool(os.getenv("TAVILY_API_KEY"))
    st.markdown(
        f'<span class="status-pill {"pill-ok" if gemini_ok else "pill-missing"}">Gemini {"OK" if gemini_ok else "Missing"}</span>'
        f'<span class="status-pill {"pill-ok" if tavily_ok else "pill-missing"}">Tavily {"OK" if tavily_ok else "Missing"}</span>'
        f'<span class="status-pill pill-ok">Open-Meteo Free</span>',
        unsafe_allow_html=True,
    )

    st.divider()
    st.subheader("🗺️ Interactive Map")
    city_input = st.text_input("Explore destination:", value=st.session_state.map_city)
    if city_input:
        st.session_state.map_city = city_input
    lat, lon, resolved = geocode_city(st.session_state.map_city)
    m = folium.Map(location=[lat, lon], zoom_start=11, tiles="CartoDB positron")
    folium.Marker([lat, lon], popup=resolved, tooltip=resolved).add_to(m)
    st_folium(m, width="100%", height=240)

    st.divider()
    st.subheader("⚡ Quick Prompts")
    for qp in [
        "Plan a 3-day trip to Islamabad. My budget is 25,000 PKR. I like historical places and nature.",
        "What is the current weather and 3-day forecast in Lahore?",
        "Find top historical places and local restaurants in Karachi.",
    ]:
        if st.button(qp, use_container_width=True):
            st.session_state.pending_prompt = qp

    st.divider()
    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

st.markdown(
    """
    <div class="hero-header">
        <h1>TravelMate AI – Your Intelligent Travel Planning Agent</h1>
        <p>Powered by CrewAI • Google Gemini • Tavily Search • Open-Meteo Weather</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not st.session_state.messages:
    st.info("👋 Welcome! Ask me to plan a trip, check weather forecasts, discover attractions, or modify an itinerary.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="🧑‍💻" if msg["role"] == "user" else "✈️"):
        st.markdown(msg["content"])

user_prompt = st.chat_input("Ask TravelMate AI anything about your next trip...")
if not user_prompt and "pending_prompt" in st.session_state:
    user_prompt = st.session_state.pop("pending_prompt")

if user_prompt:
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user", avatar="🧑‍💻"):
        st.markdown(user_prompt)

    with st.chat_message("assistant", avatar="✈️"):
        with st.spinner("Thinking and calling tools..."):
            try:
                response = run_travel_agent(user_prompt, st.session_state.messages[:-1])
                st.markdown(response)
                st.session_state.messages.append({"role": "assistant", "content": response})
            except Exception as e:
                error_msg = f"⚠️ An error occurred: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})
