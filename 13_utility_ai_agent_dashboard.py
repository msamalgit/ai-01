"""
13_utility_ai_agent_dashboard.py
==================================================
Concept: General Purpose ReAct Utility AI Agent Dashboard

This application implements a general-purpose utility AI agent using LangChain's ReAct 
agent framework (`create_agent`) powered by the DeepSeek API.

It connects to six powerful tools:
1. System Time clock
2. Wikipedia Search API
3. Weather Check (Geocoding + Open-Meteo current forecast)
4. Google Serper Web Search
5. Yahoo Finance Stock Price Checker
6. Financial Chart Generator (matplotlib plots saved as files)

Features:
- Dual execution engine: Live DeepSeek agent or offline/keyless Simulator fallback.
- Side-by-side dashboard layout:
  - Left Panel: Conversational Chat Interface & Preset quick-run queries.
  - Right Panel (Tabbed):
    - Tab 1: Real-Time Agent Reasoning Trace (THINK-ACT-OBSERVE).
    - Tab 2: Visual Output Dashboard (dynamically renders generated stock charts, 
             weather forecast cards, or Wikipedia excerpt sheets).
- Curated premium dark mode theme with Outfit/Inter fonts, emerald-indigo gradients, 
  and custom styled containers.
"""

import sys
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

import os
import json
import time
import datetime
import urllib.request
import urllib.parse
import requests
import yfinance as yf
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server environments
import matplotlib.pyplot as plt
from dotenv import load_dotenv
import gradio as gr
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langchain.agents import create_agent
from langchain_core.tools import tool

# Load environment & setup
load_dotenv()
api_key = os.getenv("DEEPSEEK_API_KEY", "")

# Ensure charts folder exists in the current directory
CHARTS_DIR = os.path.join(os.getcwd(), "charts")
os.makedirs(CHARTS_DIR, exist_ok=True)


# ── 1. Tool Definitions ───────────────────────────────────────────────────────

@tool
def get_system_time() -> str:
    """Get the current date and local time from the system clock.
    Use this for any question asking about the current date, year, month, or time.
    """
    now = datetime.datetime.now()
    return f"Current System Time: {now.strftime('%A, %d %B %Y, %I:%M:%S %p')}"


@tool
def search_wikipedia(query: str) -> str:
    """Search Wikipedia for a term and return a concise summary of the page.
    Use this for historical events, biographies, terminology, and general encyclopedia knowledge.
    
    Parameters:
    - query: The search term or topic to search on Wikipedia.
    """
    search_url = "https://en.wikipedia.org/w/api.php"
    search_params = {
        "action": "query",
        "list": "search",
        "srsearch": query,
        "format": "json",
        "utf8": 1
    }
    headers = {
        "User-Agent": "UtilityAgent/1.0 (contact@example.com) requests/2.31.0"
    }
    try:
        r = requests.get(search_url, params=search_params, headers=headers, timeout=6)
        r.raise_for_status()
        search_data = r.json()
        search_results = search_data.get("query", {}).get("search", [])
        if not search_results:
            return f"No Wikipedia results found for '{query}'."
        
        # Get the first result's page title
        best_title = search_results[0]["title"]
        
        # Fetch the summary/extract of this page
        extract_params = {
            "action": "query",
            "prop": "extracts",
            "exintro": True,
            "explaintext": True,
            "titles": best_title,
            "format": "json"
        }
        r_extract = requests.get(search_url, params=extract_params, headers=headers, timeout=6)
        r_extract.raise_for_status()
        pages = r_extract.json().get("query", {}).get("pages", {})
        
        for page_id, page_data in pages.items():
            if page_id == "-1":
                return f"Page '{best_title}' not found on Wikipedia."
            title = page_data.get("title", "")
            extract = page_data.get("extract", "")
            if not extract:
                return f"No summary extract available for '{title}'."
            
            output = {
                "title": title,
                "extract": extract[:1200]
            }
            return json.dumps(output)
            
    except Exception as e:
        return f"Error querying Wikipedia: {e}"


@tool
def get_weather(location: str) -> str:
    """Retrieve real-time weather metrics for any city/location in the world.
    Use this whenever the user asks for weather conditions, temperature, or forecasts.
    
    Parameters:
    - location: City or location name (e.g. 'Cuttack', 'Paris', 'New York').
    """
    # 1. Geocoding
    try:
        geo_url = f"https://geocoding-api.open-meteo.com/v1/search?name={urllib.parse.quote(location)}&count=1&language=en&format=json"
        r_geo = requests.get(geo_url, timeout=6)
        r_geo.raise_for_status()
        geo_data = r_geo.json()
        if "results" not in geo_data or not geo_data["results"]:
            return f"Error: Could not resolve coordinates for '{location}'."
        
        geo_result = geo_data["results"][0]
        lat = geo_result["latitude"]
        lon = geo_result["longitude"]
        city = geo_result["name"]
        country = geo_result.get("country", "Unknown")
        
        # 2. Fetch Weather Metrics
        weather_url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current_weather=true"
        r_weather = requests.get(weather_url, timeout=6)
        r_weather.raise_for_status()
        weather_data = r_weather.json()
        
        if "current_weather" not in weather_data:
            return f"Error: Could not fetch weather forecast for coordinates ({lat}, {lon})."
            
        current = weather_data["current_weather"]
        code = int(current.get("weathercode", 0))
        
        # Open-Meteo Weather Codes Mapping
        weather_codes = {
            0: "Clear Sky",
            1: "Mainly Clear", 2: "Partly Cloudy", 3: "Overcast",
            45: "Foggy", 48: "Depositing Rime Fog",
            51: "Light Drizzle", 53: "Moderate Drizzle", 55: "Dense Drizzle",
            61: "Slight Rain", 63: "Moderate Rain", 65: "Heavy Rain",
            71: "Slight Snow", 73: "Moderate Snow", 75: "Heavy Snow",
            80: "Slight Rain Showers", 81: "Moderate Rain Showers", 82: "Violent Rain Showers",
            95: "Slight Thunderstorm", 96: "Thunderstorm with Slight Hail"
        }
        desc = weather_codes.get(code, "Unspecified Weather")
        
        weather_info = {
            "city": city,
            "country": country,
            "latitude": lat,
            "longitude": lon,
            "temperature": f"{current.get('temperature')}°C",
            "windspeed": f"{current.get('windspeed')} km/h",
            "weather_code": code,
            "description": desc,
            "is_raining": code >= 51
        }
        return json.dumps(weather_info, indent=2)
    except Exception as e:
        # Fallback offline simulation coordinates if API fails
        offline_db = {
            "tokyo": {"city": "Tokyo", "country": "Japan", "latitude": 35.6895, "longitude": 139.6917, "temperature": "16.8°C", "windspeed": "12.4 km/h", "description": "Slight Rain", "is_raining": True},
            "paris": {"city": "Paris", "country": "France", "latitude": 48.8566, "longitude": 2.3522, "temperature": "19.2°C", "windspeed": "8.5 km/h", "description": "Mainly Clear", "is_raining": False},
            "new york": {"city": "New York", "country": "United States", "latitude": 40.7128, "longitude": -74.0060, "temperature": "22.5°C", "windspeed": "15.1 km/h", "description": "Partly Cloudy", "is_raining": False},
            "cuttack": {"city": "Cuttack", "country": "India", "latitude": 20.4625, "longitude": 85.8792, "temperature": "32.4°C", "windspeed": "6.2 km/h", "description": "Overcast", "is_raining": False}
        }
        lookup = location.strip().lower()
        if lookup in offline_db:
            return json.dumps(offline_db[lookup], indent=2)
        return f"Error fetching weather: {e}. (Failed to resolve online and no offline cache entry for '{location}')"


@tool
def google_search(query: str) -> str:
    """Search Google for live real-time web results, today's events, recent news, or updates.
    Use this for queries that require active search lookup that Wikipedia or other tools cannot answer.
    
    Parameters:
    - query: The search query.
    """
    api_key_serper = os.getenv("SERPER_API_KEY", "")
    if not api_key_serper or "your_serper" in api_key_serper.lower():
        print("⚠️ [Search Tool] SERPER_API_KEY missing. Returning mock web search results...")
        if "nvidia" in query.lower() or "nvda" in query.lower():
            return "• NVIDIA Stock News: NVDA stock rallied 4.2% today following reports of surging demand for its next-gen Blackwell AI platform chips.\n• Technology Trends: Tech giants accelerate data center capital expenditures, reinforcing NVIDIA's hardware leadership position."
        if "weather" in query.lower():
            return "• Weather updates: Regional warning issued for sudden coastal showers. Temperatures remain warm with high relative humidity."
        return f"Mock search result for '{query}': Found related technology blogs and news articles."
        
    print(f"📡 [Search Tool] Querying Google Serper API: '{query}'...")
    try:
        url = "https://google.serper.dev/search"
        payload = json.dumps({"q": query})
        headers = {
            'X-API-KEY': api_key_serper,
            'Content-Type': 'application/json'
        }
        req = urllib.request.Request(url, data=payload.encode('utf-8'), headers=headers, method='POST')
        with urllib.request.urlopen(req, timeout=6) as response:
            res_data = json.loads(response.read().decode('utf-8'))
            snippets = []
            if "organic" in res_data:
                for item in res_data["organic"][:4]:
                    snippets.append(f"• {item.get('title')}: {item.get('snippet')}")
                return "\n".join(snippets)
            return str(res_data)
    except Exception as e:
        return f"Error executing web search: {e}"


@tool
def get_stock_price(ticker: str) -> str:
    """Fetch real-time stock price and key market information for a given ticker symbol using Yahoo Finance.
    Use this for checking stock quotes, changes, day ranges, volume, and company financials.
    
    Parameters:
    - ticker: The stock ticker symbol (e.g. 'AAPL', 'NVDA', 'MSFT', 'TSLA').
    """
    try:
        ticker = ticker.strip().upper()
        stock = yf.Ticker(ticker)
        
        info = stock.info
        if not info or len(info) < 5:
            # Fallback to history close if info dict is empty/blocked
            hist = stock.history(period="1d")
            if hist.empty:
                return f"Error: Could not retrieve stock data for ticker '{ticker}'."
            close_price = hist["Close"].iloc[-1]
            return json.dumps({
                "ticker": ticker,
                "company_name": ticker,
                "current_price": f"${close_price:.2f}",
                "previous_close": "N/A",
                "price_change": "N/A",
                "percentage_change": "N/A",
                "day_high": "N/A",
                "day_low": "N/A",
                "volume": "N/A",
                "market_cap": "N/A",
                "currency": "USD",
                "note": "Fetched from recent close history due to standard info rate-limiting."
            }, indent=2)
            
        current_price = info.get("currentPrice") or info.get("regularMarketPrice") or info.get("navPrice")
        previous_close = info.get("previousClose")
        
        price_change = 0.0
        pct_change = 0.0
        if current_price and previous_close:
            price_change = current_price - previous_close
            pct_change = (price_change / previous_close) * 100.0
            
        data = {
            "ticker": ticker,
            "company_name": info.get("longName", ticker),
            "current_price": f"${current_price:,.2f}" if current_price else "N/A",
            "previous_close": f"${previous_close:,.2f}" if previous_close else "N/A",
            "price_change": f"${price_change:+,.2f}",
            "percentage_change": f"{pct_change:+.2f}%",
            "day_high": f"${info.get('dayHigh', 0.0):,.2f}",
            "day_low": f"${info.get('dayLow', 0.0):,.2f}",
            "volume": f"{info.get('volume', 0):,}",
            "market_cap": f"${info.get('marketCap', 0):,}" if info.get('marketCap') else "N/A",
            "currency": info.get("currency", "USD")
        }
        return json.dumps(data, indent=2)
    except Exception as e:
        return f"Error fetching stock price: {e}"


@tool
def generate_stock_chart(ticker: str, period: str = "1mo") -> str:
    """Generate a historical price line chart for a stock ticker and save it as a PNG image in the workspace.
    Use this whenever the user explicitly asks for a stock chart, price plot, or historical visual trend.
    
    Parameters:
    - ticker: The stock ticker symbol (e.g. 'AAPL', 'NVDA', 'TSLA').
    - period: The historical time period. Options: '5d', '1mo', '3mo', '6mo', '1y'. Defaults to '1mo'.
    """
    ticker = ticker.strip().upper()
    period = period.strip().lower()
    
    if period not in ['5d', '1mo', '3mo', '6mo', '1y']:
        period = '1mo'
        
    try:
        stock = yf.Ticker(ticker)
        hist = stock.history(period=period)
        if hist.empty:
            return f"Error: No historical data found for ticker '{ticker}' with period '{period}'."
            
        # Clear existing matplotlib figures to avoid overlaps in thread loops
        plt.clf()
        plt.close('all')
        
        # Design a premium dark-themed chart
        plt.style.use('dark_background')
        fig, ax = plt.subplots(figsize=(10, 5), dpi=150)
        
        # Decide green or red trend color
        color = '#10b981'  # emerald green
        first_price = hist['Close'].iloc[0]
        last_price = hist['Close'].iloc[-1]
        if last_price < first_price:
            color = '#ef4444'  # rose red
            
        # Plotting the Close price
        ax.plot(hist.index, hist['Close'], color=color, linewidth=2.5, label='Close Price')
        # Gradient area fill
        ax.fill_between(hist.index, hist['Close'], hist['Close'].min() * 0.99, color=color, alpha=0.15)
        
        # Title and Labels styling
        title = f"{ticker} Stock Price Chart ({period.upper()})"
        ax.set_title(title, fontsize=14, fontweight='bold', color='#f8fafc', pad=15)
        ax.set_ylabel('Price (USD)', fontsize=11, color='#cbd5e1')
        ax.set_xlabel('Date', fontsize=11, color='#cbd5e1')
        
        # Grid lines & Border customization
        ax.grid(True, linestyle='--', alpha=0.15, color='#64748b')
        for spine in ax.spines.values():
            spine.set_color('#334155')
            spine.set_linewidth(1.2)
            
        ax.tick_params(colors='#94a3b8', labelsize=9)
        
        # Annotating the last price
        ax.annotate(f"${last_price:.2f}", 
                    xy=(hist.index[-1], last_price),
                    xytext=(hist.index[-1], last_price + (hist['Close'].max() - hist['Close'].min())*0.03),
                    arrowprops=dict(facecolor=color, shrink=0.08, width=1, headwidth=4, headlength=4),
                    fontsize=9, color='#f8fafc', fontweight='bold')
        
        plt.tight_layout()
        
        filename = f"{ticker}_{period}.png"
        filepath = os.path.join(CHARTS_DIR, filename)
        
        # Save figure with custom facecolor to blend with dashboard
        fig.savefig(filepath, facecolor='#0f172a', edgecolor='none', bbox_inches='tight')
        plt.close(fig)
        
        return f"Successfully generated chart for {ticker} for {period}. Saved to file path: {filepath}"
    except Exception as e:
        return f"Error generating stock chart: {e}"


# List of tools to register with the agent
UTILITY_TOOLS = [
    get_system_time,
    search_wikipedia,
    get_weather,
    google_search,
    get_stock_price,
    generate_stock_chart
]


# ── 2. Build the Live ReAct Agent Core ───────────────────────────────────────

def build_live_agent():
    """Build the ChatDeepSeek AgentExecutor graph using the custom create_agent framework."""
    if not api_key or "your_deepseek" in api_key.lower():
        return None
    
    return create_agent(
        model="deepseek:deepseek-chat",
        tools=UTILITY_TOOLS,
        system_prompt=(
            "You are the Ultimate General Purpose Utility AI Agent. "
            "You have access to Wikipedia search, real-time weather metrics, Google Web Search, "
            "system clock time, stock quote checker, and stock price chart generation.\n\n"
            "Execution Guidelines:\n"
            "1. Always use get_system_time for questions about current system time, dates, or days.\n"
            "2. Use search_wikipedia for general informational terms, biographies, and historical lookups.\n"
            "3. Use get_weather to check real-time weather for cities.\n"
            "4. Use get_stock_price to look up current stock quote figures.\n"
            "5. Use generate_stock_chart to produce historical price trend plots when stock charts are requested.\n"
            "6. Use google_search for search queries not covered by local tools or Wikipedia.\n"
            "Analyze the query, determine the exact tool(s) to call, execute them sequentially, and summarize your findings clearly."
        )
    )

LIVE_AGENT = build_live_agent()


# ── 3. High-Fidelity Hybrid Simulation Presets ────────────────────────────────

# Simulated results with matching agent reasoning traces
SIMULATED_PRESETS = {
    "what is the current system date and time?": {
        "final_answer": "I have retrieved the current time from the system clock.",
        "trace": "### 🧠 THINK (Cycle 1)\nThe user wants to know the current system date and time.\nI will query the local system time clock tool.\n\n### 🎬 ACT (Call Tool)\nCalling `get_system_time` with no parameters.\n\n### 👁️ OBSERVE (Tool Output)\n\"Current System Time: {current_time}\"\n\n### 🏁 THINK (Cycle 2)\nI have obtained the current system date and time successfully. I will formulate a friendly final response summarizing this information.",
        "tool_call": "get_system_time",
        "tool_args": {}
    },
    "search wikipedia for artificial intelligence": {
        "final_answer": "I have fetched a summary of Artificial Intelligence from Wikipedia.",
        "trace": "### 🧠 THINK (Cycle 1)\nThe user is asking for information about 'Artificial Intelligence' from Wikipedia.\nI will invoke the Wikipedia Search tool.\n\n### 🎬 ACT (Call Tool)\nCalling `search_wikipedia` with parameters:\n```json\n{\n  \"query\": \"Artificial Intelligence\"\n}\n```\n\n### 👁️ OBSERVE (Tool Output)\n```json\n{\n  \"title\": \"Artificial intelligence\",\n  \"extract\": \"Artificial intelligence (AI) is intelligence exhibited by machines, particularly computer systems. It is a field of research in computer science that develops and studies methods and software that enable machines to perceive their environment and use learning and intelligence to take actions that maximize their chances of achieving defined goals.\"\n}\n```\n\n### 🏁 THINK (Cycle 2)\nI have received the Wikipedia summary details. I will present this definition clearly to the user.",
        "tool_call": "search_wikipedia",
        "tool_args": {"query": "Artificial Intelligence"}
    },
    "check the weather in Paris": {
        "final_answer": "According to the latest meteorological reports, the weather in Paris, France is currently Mainly Clear with a temperature of 19.2°C.",
        "trace": "### 🧠 THINK (Cycle 1)\nThe user wants to check the current weather in Paris.\nI will invoke the weather tool which geocodes the city name and retrieves current forecast details.\n\n### 🎬 ACT (Call Tool)\nCalling `get_weather` with parameters:\n```json\n{\n  \"location\": \"Paris\"\n}\n```\n\n### 👁️ OBSERVE (Tool Output)\n```json\n{\n  \"city\": \"Paris\",\n  \"country\": \"France\",\n  \"latitude\": 48.8566,\n  \"longitude\": 2.3522,\n  \"temperature\": \"19.2°C\",\n  \"windspeed\": \"8.5 km/h\",\n  \"weather_code\": 1,\n  \"description\": \"Mainly Clear\",\n  \"is_raining\": false\n}\n```\n\n### 🏁 THINK (Cycle 2)\nThe weather metrics were successfully parsed. I will compile a structured summary detailing the temperature, wind speed, and sky conditions.",
        "tool_call": "get_weather",
        "tool_args": {"location": "Paris"}
    },
    "get the stock price of Apple (AAPL)": {
        "final_answer": "Here is the stock summary for Apple Inc. (AAPL). The current price is $189.84 with a change of +1.15% today.",
        "trace": "### 🧠 THINK (Cycle 1)\nThe user wants the current stock price details for Apple (AAPL).\nI will check the real-time stock price checker tool.\n\n### 🎬 ACT (Call Tool)\nCalling `get_stock_price` with parameters:\n```json\n{\n  \"ticker\": \"AAPL\"\n}\n```\n\n### 👁️ OBSERVE (Tool Output)\n```json\n{\n  \"ticker\": \"AAPL\",\n  \"company_name\": \"Apple Inc.\",\n  \"current_price\": \"$189.84\",\n  \"previous_close\": \"$187.68\",\n  \"price_change\": \"+$2.16\",\n  \"percentage_change\": \"+1.15%\",\n  \"day_high\": \"$190.58\",\n  \"day_low\": \"$186.99\",\n  \"volume\": \"52,425,100\",\n  \"market_cap\": \"$2,980,000,000,000\",\n  \"currency\": \"USD\"\n}\n```\n\n### 🏁 THINK (Cycle 2)\nI have retrieved the stock metrics. I will format this into a clear financial quotation card for the user.",
        "tool_call": "get_stock_price",
        "tool_args": {"ticker": "AAPL"}
    },
    "generate a stock chart for Nvidia (NVDA) for 3 months": {
        "final_answer": "I have generated a 3-month historical price line chart for Nvidia (NVDA). Check the Visual Dashboard on the right to view it.",
        "trace": "### 🧠 THINK (Cycle 1)\nThe user wants a stock price chart for Nvidia (NVDA) spanning the last 3 months.\nI will execute the financial chart generator tool.\n\n### 🎬 ACT (Call Tool)\nCalling `generate_stock_chart` with parameters:\n```json\n{\n  \"ticker\": \"NVDA\",\n  \"period\": \"3mo\"\n}\n```\n\n### 👁️ OBSERVE (Tool Output)\n\"Successfully generated chart for NVDA for 3mo. Saved to file path: {charts_path}\"\n\n### 🏁 THINK (Cycle 2)\nThe historical plot was rendered and saved to disk. I will notify the user that the chart is ready and visible in their dashboard.",
        "tool_call": "generate_stock_chart",
        "tool_args": {"ticker": "NVDA", "period": "3mo"}
    },
    "search Google for the latest news on AI agents": {
        "final_answer": "Here are the latest news items retrieved from search results regarding AI agents:\n\n- Surging interest in autonomous multi-agent task execution frameworks.\n- Tech giants announce native support for agentic AI applications.",
        "trace": "### 🧠 THINK (Cycle 1)\nThe user wants current news on AI agents.\nI will run a Google web search via Serper API.\n\n### 🎬 ACT (Call Tool)\nCalling `google_search` with parameters:\n```json\n{\n  \"query\": \"latest news on AI agents 2026\"\n}\n```\n\n### 👁️ OBSERVE (Tool Output)\n\"• NVIDIA Stock News: NVDA stock rallied 4.2% today following reports of surging demand...\n• Technology Trends: Tech giants accelerate data center capital expenditures...\"\n\n### 🏁 THINK (Cycle 2)\nI have fetched recent news updates. I will summarize these search highlights for the user.",
        "tool_call": "google_search",
        "tool_args": {"query": "latest news on AI agents 2026"}
    }
}


# ── 4. Card Generation Helpers ────────────────────────────────────────────────

def create_weather_html(info):
    """Generate a premium styled weather card."""
    emoji = "☀️"
    code = info.get("weather_code", 0)
    if code >= 95:
        emoji = "⛈️"
    elif code >= 71:
        emoji = "❄️"
    elif code >= 51:
        emoji = "🌧️"
    elif code >= 45:
        emoji = "🌫️"
    elif code >= 1:
        emoji = "⛅"
        
    return f"""
    <div style="background: linear-gradient(135deg, #112d1b, #07150c); border: 1px solid #1c472d; border-radius: 12px; padding: 20px; color: #f8fafc; font-family: 'Inter', 'Outfit', sans-serif;">
      <div style="display: flex; justify-content: space-between; align-items: center;">
        <div>
          <h3 style="margin: 0; font-size: 24px; color: #f8fafc;">{info.get('city')}, {info.get('country')}</h3>
          <p style="margin: 4px 0 0 0; color: #a7f3d0; font-size: 14px; font-weight: 500;">LIVE WEATHER CONDITIONS</p>
        </div>
        <span style="font-size: 44px; filter: drop-shadow(0 0 8px rgba(16,185,129,0.3));">{emoji}</span>
      </div>
      <div style="margin-top: 20px; display: flex; align-items: baseline;">
        <span style="font-size: 52px; font-weight: 800; color: #10b981; text-shadow: 0 0 10px rgba(16,185,129,0.2);">{info.get('temperature')}</span>
        <span style="margin-left: 15px; font-size: 18px; color: #cbd5e1; font-weight: 500;">{info.get('description')}</span>
      </div>
      <div style="margin-top: 22px; border-top: 1px solid #1c472d; padding-top: 15px; display: grid; grid-template-columns: 1fr 1fr; gap: 12px; font-size: 14px;">
        <div><span style="color: #6ee7b7; font-weight: 500;">Wind Speed:</span> {info.get('windspeed')}</div>
        <div><span style="color: #6ee7b7; font-weight: 500;">Precipitation:</span> {'Rain Active' if info.get('is_raining') else 'Dry / Clear'}</div>
        <div><span style="color: #6ee7b7; font-weight: 500;">Latitude:</span> {info.get('latitude'):.4f}</div>
        <div><span style="color: #6ee7b7; font-weight: 500;">Longitude:</span> {info.get('longitude'):.4f}</div>
      </div>
    </div>
    """

def create_stock_html(info):
    """Generate a premium styled stock price card."""
    pct = info.get("percentage_change", "0%")
    change_color = "#ef4444" # red
    change_bg = "rgba(239, 68, 68, 0.15)"
    if pct.startswith("+") or float(pct.replace("%", "").strip()) >= 0:
        change_color = "#10b981" # green
        change_bg = "rgba(16, 185, 129, 0.15)"
        
    return f"""
    <div style="background: linear-gradient(135deg, #1a2238, #0b0f19); border: 1px solid #233554; border-radius: 12px; padding: 20px; color: #f8fafc; font-family: 'Inter', 'Outfit', sans-serif;">
      <div style="display: flex; justify-content: space-between; align-items: flex-start;">
        <div>
          <h3 style="margin: 0; font-size: 22px; color: #f8fafc;">{info.get('company_name')}</h3>
          <p style="margin: 4px 0 0 0; color: #60a5fa; font-weight: bold; font-size: 14px;">{info.get('ticker')} • STOCK QUOTE</p>
        </div>
        <span style="padding: 6px 12px; border-radius: 8px; font-size: 14px; font-weight: bold; background-color: {change_bg}; color: {change_color}; border: 1px solid {change_color}40;">
          {pct}
        </span>
      </div>
      <div style="margin-top: 20px;">
        <div style="font-size: 48px; font-weight: 800; color: #f8fafc; letter-spacing: -1px;">{info.get('current_price')}</div>
        <div style="font-size: 14px; color: {change_color}; margin-top: 4px; font-weight: 500;">{info.get('price_change')} Today</div>
      </div>
      <div style="margin-top: 22px; border-top: 1px solid #233554; padding-top: 15px; display: grid; grid-template-columns: 1fr 1fr; gap: 12px; font-size: 14px;">
        <div><span style="color: #93c5fd; font-weight: 500;">Day Range:</span> {info.get('day_low')} - {info.get('day_high')}</div>
        <div><span style="color: #93c5fd; font-weight: 500;">Volume:</span> {info.get('volume')}</div>
        <div><span style="color: #93c5fd; font-weight: 500;">Market Cap:</span> {info.get('market_cap')}</div>
        <div><span style="color: #93c5fd; font-weight: 500;">Prev Close:</span> {info.get('previous_close')}</div>
      </div>
    </div>
    """

def create_wikipedia_html(info):
    """Generate a premium styled Wikipedia card."""
    return f"""
    <div style="background: linear-gradient(135deg, #1e1b4b, #0f0a2a); border: 1px solid #312e81; border-radius: 12px; padding: 20px; color: #f8fafc; font-family: 'Inter', 'Outfit', sans-serif;">
      <div style="display: flex; align-items: center; gap: 15px; border-bottom: 1px solid #312e81; padding-bottom: 12px; margin-bottom: 15px;">
        <div style="background-color: #f8fafc; color: #0f172a; width: 38px; height: 38px; border-radius: 50%; display: flex; align-items: center; justify-content: center; font-weight: bold; font-size: 22px; font-family: serif; box-shadow: 0 0 10px rgba(248,250,252,0.2);">W</div>
        <div>
          <h3 style="margin: 0; font-size: 20px; color: #f8fafc; font-weight: bold;">{info.get('title')}</h3>
          <p style="margin: 2px 0 0 0; color: #818cf8; font-size: 12px; font-weight: 500;">WIKIPEDIA ENCYCLOPEDIA</p>
        </div>
      </div>
      <p style="margin: 0; line-height: 1.7; font-size: 14.5px; color: #cbd5e1; max-height: 250px; overflow-y: auto; padding-right: 8px;">
        {info.get('extract')}
      </p>
    </div>
    """


# ── 5. Chat and Trace Handlers ────────────────────────────────────────────────

def get_latest_chart():
    """Scan CHARTS_DIR for the most recently modified PNG stock chart."""
    if not os.path.exists(CHARTS_DIR):
        return None
    files = [os.path.join(CHARTS_DIR, f) for f in os.listdir(CHARTS_DIR) if f.endswith('.png')]
    if not files:
        return None
    return max(files, key=os.path.getmtime)

def run_agent_turn(user_message, history, engine_mode):
    """Processes one chat turn, yielding updated history, reasoning trace, and visual dashboard updates."""
    history = history or []
    query = user_message.strip()
    
    # Track files in the charts directory prior to running tools
    initial_chart = get_latest_chart()
    
    def append_chat(hist, q, response_text):
        new_hist = list(hist)
        new_hist.append({"role": "user", "content": q})
        new_hist.append({"role": "assistant", "content": response_text})
        return new_hist

    # ── CASE A: Interactive / Hybrid Simulator ──
    if engine_mode == "Interactive Simulator" or not LIVE_AGENT:
        lookup_key = query.lower().rstrip("?")
        
        # Match against preset queries
        matched_preset = None
        for key in SIMULATED_PRESETS:
            if key.lower() in lookup_key or lookup_key in key.lower():
                matched_preset = SIMULATED_PRESETS[key]
                break
                
        if matched_preset:
            trace_output = ""
            for block in matched_preset["trace"].split("\n\n"):
                # Dynamically insert time for clock preset simulation
                if "{current_time}" in block:
                    curr_str = datetime.datetime.now().strftime('%A, %d %B %Y, %I:%M:%S %p')
                    block = block.replace("{current_time}", curr_str)
                # Dynamically insert path for chart preset simulation
                if "{charts_path}" in block:
                    block = block.replace("{charts_path}", os.path.join(CHARTS_DIR, "NVDA_3mo.png"))
                    
                trace_output += block + "\n\n"
                yield (
                    append_chat(history, query, "⏳ Agent reasoning... please check the trace panel."),
                    trace_output,
                    gr.update(visible=True),  # Keep trace panel
                    gr.update(),              # HTML card unchanged
                    gr.update()               # Image unchanged
                )
                time.sleep(1.0)
            
            # Execute actual tool logic under the hood in simulator to make it a hybrid live dashboard!
            final_ans = matched_preset["final_answer"]
            card_html = ""
            chart_path = None
            
            t_name = matched_preset["tool_call"]
            t_args = matched_preset["tool_args"]
            
            try:
                if t_name == "get_system_time":
                    t_out = get_system_time.invoke(t_args)
                    final_ans = f"Current Time details: **{t_out}**"
                elif t_name == "search_wikipedia":
                    t_out = search_wikipedia.invoke(t_args)
                    data = json.loads(t_out)
                    card_html = create_wikipedia_html(data)
                    final_ans = f"Here is the Wikipedia information for **{data['title']}**:\n\n{data['extract'][:280]}..."
                elif t_name == "get_weather":
                    t_out = get_weather.invoke(t_args)
                    data = json.loads(t_out)
                    card_html = create_weather_html(data)
                    final_ans = f"Currently in **{data['city']}, {data['country']}**: {data['description']} with a temperature of **{data['temperature']}**."
                elif t_name == "get_stock_price":
                    t_out = get_stock_price.invoke(t_args)
                    data = json.loads(t_out)
                    card_html = create_stock_html(data)
                    final_ans = f"Quote for **{data['company_name']} ({data['ticker']})**: **{data['current_price']}** ({data['percentage_change']} change today)."
                elif t_name == "generate_stock_chart":
                    t_out = generate_stock_chart.invoke(t_args)
                    chart_path = get_latest_chart()
                    final_ans = f"Successfully generated stock price chart for **{t_args['ticker']}** over **{t_args.get('period', '1mo')}**."
                elif t_name == "google_search":
                    t_out = google_search.invoke(t_args)
                    final_ans = f"Here is what I found on Google:\n\n{t_out}"
            except Exception as e:
                final_ans = f"[Simulation Tool Execution Error] {e}"
                
            # Yield final outputs
            yield (
                append_chat(history, query, final_ans),
                matched_preset["trace"].replace("{current_time}", datetime.datetime.now().strftime('%H:%M:%S')),
                gr.update(visible=True),
                gr.update(value=card_html, visible=bool(card_html)),
                gr.update(value=chart_path, visible=bool(chart_path))
            )
        else:
            instructions = (
                "Hi! I am currently running in **Simulation Demo Mode**.\n\n"
                "Please query one of the preset options or type a matching prompt:\n"
                "1. *'What is the current system date and time?'*\n"
                "2. *'Search Wikipedia for Artificial Intelligence'*\n"
                "3. *'Check the weather in Paris'*\n"
                "4. *'Get the stock price of Apple (AAPL)'*\n"
                "5. *'Generate a stock chart for Nvidia (NVDA) for 3 months'*\n"
                "6. *'Search Google for the latest news on AI agents'*"
            )
            sim_trace = "### 🧠 THINK (Cycle 1)\nPrompt does not match a preset. Providing simulator instructions to the user."
            yield (
                append_chat(history, query, instructions),
                sim_trace,
                gr.update(visible=True),
                gr.update(value="", visible=False),
                gr.update(value=None, visible=False)
            )

    # ── CASE B: Live DeepSeek Agent ──
    else:
        try:
            yield (
                append_chat(history, query, "⏳ Dispatching ReAct loop in DeepSeek..."),
                "### 🧠 THINK (Cycle 1)\nInitializing conversation state and connecting to ChatDeepSeek...",
                gr.update(visible=True),
                gr.update(visible=False),
                gr.update(visible=False)
            )
            
            # Format chat history
            formatted_history = []
            for h in history:
                if isinstance(h, dict):
                    role = h.get("role")
                    content = h.get("content")
                elif isinstance(h, (list, tuple)) and len(h) >= 2:
                    formatted_history.append(HumanMessage(content=h[0]))
                    formatted_history.append(AIMessage(content=h[1]))
                    continue
                else:
                    role = getattr(h, "role", None)
                    content = getattr(h, "content", None)
                    
                if role == "user":
                    formatted_history.append(HumanMessage(content=content))
                elif role == "assistant":
                    formatted_history.append(AIMessage(content=content))
            
            # Invoke live compiled agent
            result = LIVE_AGENT.invoke({
                "messages": formatted_history + [HumanMessage(content=query)]
            })
            
            # Construct formatted markdown trace and parse tool outputs for cards
            trace_builder = []
            messages = result.get("messages", [])
            step_idx = 1
            final_output = "No answer returned."
            card_html = ""
            chart_path = None
            
            for msg in messages:
                if msg in formatted_history or isinstance(msg, HumanMessage):
                    continue
                role = msg.__class__.__name__
                
                if role == "AIMessage" and getattr(msg, "tool_calls", None):
                    content = msg.content or ""
                    if "<think>" in content:
                        content = content.replace("<think>", "").replace("</think>", "").strip()
                    
                    trace_builder.append(f"### 🧠 THINK (Cycle {step_idx})\n{content}\n")
                    for tc in msg.tool_calls:
                        trace_builder.append(f"### 🎬 ACT (Call Tool)\nCalling `{tc['name']}` with parameter inputs:\n```json\n{json.dumps(tc['args'], indent=2)}\n```\n")
                    step_idx += 1
                    
                elif role == "ToolMessage":
                    content_str = str(msg.content)
                    
                    # Intercept JSON strings to display nice cards on the Visual Tab
                    if msg.name == "get_weather":
                        try:
                            parsed = json.loads(content_str)
                            card_html = create_weather_html(parsed)
                        except Exception:
                            pass
                    elif msg.name == "get_stock_price":
                        try:
                            parsed = json.loads(content_str)
                            card_html = create_stock_html(parsed)
                        except Exception:
                            pass
                    elif msg.name == "search_wikipedia":
                        try:
                            parsed = json.loads(content_str)
                            card_html = create_wikipedia_html(parsed)
                        except Exception:
                            pass
                    
                    try:
                        parsed_obs = json.loads(content_str)
                        formatted_obs = json.dumps(parsed_obs, indent=2)
                    except Exception:
                        formatted_obs = content_str
                        
                    trace_builder.append(f"### 👁️ OBSERVE (Tool Output)\n```json\n{formatted_obs}\n```\n")
                    
                elif role == "AIMessage" and not getattr(msg, "tool_calls", None):
                    final_output = msg.content
            
            # Check if a new chart image was saved to the charts directory during execution
            current_chart = get_latest_chart()
            if current_chart != initial_chart and current_chart is not None:
                chart_path = current_chart
                
            if not trace_builder:
                trace_builder.append("### 🧠 THINK (Cycle 1)\nPrompt does not require external tools. Formulating direct response.")
                
            yield (
                append_chat(history, query, final_output),
                "\n".join(trace_builder),
                gr.update(visible=True),
                gr.update(value=card_html, visible=bool(card_html)),
                gr.update(value=chart_path, visible=bool(chart_path))
            )
            
        except Exception as e:
            err_msg = f"Live agent connection error: {e}"
            yield (
                append_chat(history, query, f"❌ Request failed. {err_msg}"),
                f"### ⚠️ ERROR\n{err_msg}",
                gr.update(visible=True),
                gr.update(value="", visible=False),
                gr.update(value=None, visible=False)
            )


# ── 6. Gradio Blocks Dashboard Setup ──────────────────────────────────────────

custom_css = """
body, .gradio-container {
    background-color: #0b0f19 !important; /* Premium deep space background */
    font-family: 'Inter', 'Outfit', sans-serif !important;
    color: #e2e8f0 !important;
}
.glass-header {
    background: linear-gradient(135deg, #111827 0%, #030712 100%);
    border: 1px solid #1f2937;
    border-radius: 14px;
    padding: 26px;
    margin-bottom: 24px;
    box-shadow: 0 4px 30px rgba(0, 0, 0, 0.5);
}
.sidebar-panel {
    background-color: #111827 !important;
    border: 1px solid #1f2937 !important;
    border-radius: 12px !important;
    padding: 18px !important;
    height: 600px;
    overflow-y: auto;
}
.visual-output-container {
    background-color: #111827 !important;
    border: 1px solid #1f2937 !important;
    border-radius: 12px !important;
    padding: 20px !important;
    min-height: 400px;
    display: flex;
    flex-direction: column;
    justify-content: center;
}
.chatbot-panel {
    border: 1px solid #1f2937 !important;
    border-radius: 12px !important;
    background-color: #030712 !important;
}
.footer-text {
    text-align: center;
    color: #4b5563;
    margin-top: 30px;
    font-size: 0.9em;
}
.preset-btn {
    text-align: left !important;
    font-size: 0.85em !important;
    background-color: #1f2937 !important;
    border: 1px solid #374151 !important;
    color: #60a5fa !important;
    margin-bottom: 8px;
    border-radius: 8px !important;
    transition: all 0.2s ease-in-out;
}
.preset-btn:hover {
    background-color: #374151 !important;
    border-color: #60a5fa !important;
}
"""

with gr.Blocks(title="Utility AI Agent Dashboard") as demo:
    
    # ── HEADER ──
    with gr.Row(elem_classes="glass-header"):
        with gr.Column():
            gr.Markdown(
                "# 🚀 GENERAL PURPOSE UTILITY REACT AGENT COMMAND CENTER\n"
                "A premium multi-utility AI assistant powered by **LangChain + DeepSeek**. "
                "Ask queries about stock tickers, financial charts, current weather status, Wikipedia searches, "
                "or system clock values to see the agent execute tools inside a ReAct reasoning cycle."
            )
            with gr.Row():
                mode_selector = gr.Radio(
                    choices=["Interactive Simulator", "Live DeepSeek Agent"],
                    value="Live DeepSeek Agent" if (api_key and "your_deepseek" not in api_key.lower()) else "Interactive Simulator",
                    label="Active Execution Engine",
                    interactive=True,
                    info="Select 'Interactive Simulator' to run offline queries instantly if you do not have an active LLM key."
                )

    # ── MAIN LAYOUT ──
    with gr.Row():
        
        # Left Panel: Presets and Chat
        with gr.Column(scale=5):
            gr.Markdown("### 🛠️ Quick Action Presets")
            with gr.Column():
                btn_time = gr.Button("📅 Get current system date and time", elem_classes="preset-btn")
                btn_wiki = gr.Button("📖 Search Wikipedia for Artificial Intelligence", elem_classes="preset-btn")
                btn_weather = gr.Button("⛅ Check the weather in Paris", elem_classes="preset-btn")
                btn_price = gr.Button("💰 Get the stock price of Apple (AAPL)", elem_classes="preset-btn")
                btn_chart = gr.Button("📈 Generate a stock chart for Nvidia (NVDA) for 3 months", elem_classes="preset-btn")
                btn_search = gr.Button("🔍 Search Google for the latest news on AI agents", elem_classes="preset-btn")
                
            gr.Markdown("### 💬 Advisor Chatbot Interface")
            chatbot = gr.Chatbot(elem_classes="chatbot-panel", height=420)
            
            with gr.Row():
                user_input = gr.Textbox(
                    placeholder="Type your question or query here...",
                    show_label=False,
                    scale=8
                )
                submit_btn = gr.Button("Submit", variant="primary", scale=2)

        # Right Panel: System Reasoning Trace & Visual Output
        with gr.Column(scale=5):
            with gr.Tabs():
                with gr.TabItem("🧠 ReAct Reasoning Trace"):
                    trace_pane = gr.Markdown(
                        "### ⏳ Waiting for Agent Execution...\n"
                        "When you submit a query, the step-by-step thinking processes, tool arguments, "
                        "and raw outputs of each ReAct cycle will stream here in real time.",
                        elem_classes="sidebar-panel"
                    )
                with gr.TabItem("📊 Visual Output Dashboard"):
                    with gr.Column(elem_classes="visual-output-container"):
                        gr.Markdown("#### Dynamic Visual Asset Panel")
                        card_display = gr.HTML(
                            value="<div style='color: #4b5563; text-align: center; padding: 40px;'>Submit a weather, Wikipedia, or stock price query to see live rendered information cards.</div>",
                            visible=True
                        )
                        image_display = gr.Image(
                            label="Generated Stock Chart",
                            visible=False
                        )

    # ── FOOTER ──
    gr.Markdown(
        "Utility Agentathon 4.0 • Designed for Tech Leaders Hub • Powered by LangChain, DeepSeek & Matplotlib",
        elem_classes="footer-text"
    )

    # ── INTERACTIVE LOGIC ──
    def process_chat(message, history, mode):
        # Clean displays before starting a new execution loop
        yield (
            history,
            "### 🧠 THINK (Cycle 1)\nConnecting to agent engine...",
            gr.update(visible=True),
            gr.update(value="", visible=False),
            gr.update(value=None, visible=False)
        )
        
        for hist_update, trace_update, t_vis, c_update, i_update in run_agent_turn(message, history, mode):
            yield hist_update, trace_update, t_vis, c_update, i_update

    # Submit actions
    submit_btn.click(
        fn=process_chat,
        inputs=[user_input, chatbot, mode_selector],
        outputs=[chatbot, trace_pane, trace_pane, card_display, image_display]
    )
    user_input.submit(
        fn=process_chat,
        inputs=[user_input, chatbot, mode_selector],
        outputs=[chatbot, trace_pane, trace_pane, card_display, image_display]
    )

    # Preset button actions
    def set_input(text):
        return text

    btn_time.click(fn=set_input, inputs=[gr.State("What is the current system date and time?")], outputs=[user_input])
    btn_wiki.click(fn=set_input, inputs=[gr.State("Search Wikipedia for Artificial Intelligence")], outputs=[user_input])
    btn_weather.click(fn=set_input, inputs=[gr.State("Check the weather in Paris")], outputs=[user_input])
    btn_price.click(fn=set_input, inputs=[gr.State("Get the stock price of Apple (AAPL)")], outputs=[user_input])
    btn_chart.click(fn=set_input, inputs=[gr.State("Generate a stock chart for Nvidia (NVDA) for 3 months")], outputs=[user_input])
    btn_search.click(fn=set_input, inputs=[gr.State("Search Google for the latest news on AI agents")], outputs=[user_input])

# ── 7. Main Entry Point ───────────────────────────────────────────────────────

if __name__ == "__main__":
    if not api_key or "your_deepseek" in api_key.lower():
        print("\033[93m")
        print("=" * 72)
        print("💡 CAPSTONE NOTICE: DEEPSEEK_API_KEY is not configured in .env.")
        print("   The UI will launch in 'Interactive Simulator' mode by default.")
        print("   Configure your key to unlock real-time live DeepSeek ReAct execution!")
        print("=" * 72)
        print("\033[0m")
    port = 7860
    launched = False
    while not launched and port < 7900:
        try:
            demo.launch(server_name="127.0.0.1", server_port=port, share=False, css=custom_css)
            launched = True
        except OSError:
            print(f"⚠️ Port {port} is occupied. Trying next port {port + 1}...")
            port += 1
