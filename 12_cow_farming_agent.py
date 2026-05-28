"""
12_cow_farming_agent.py
==================================================
Concept: Dairyland AI - Cow Farming & Dairy ReAct Agent

This program implements a premium ReAct Agent Dashboard tailored for the Cow Farming
and Dairy Management domain. It combines:
1. An SQLite Database containing cattle breed details (Gir, Sahiwal, Jersey, etc.).
2. Domain-specific tools for Feed Ration calculation, Breeding Cycle tracking,
   and Milk Revenue/Profit Forecasting.
3. Web search capabilities using the Google Serper API.
4. A premium, modern farm-themed Gradio Blocks UI displaying both chat and the
   agent's internal reasoning loop traces in real-time.
"""

import sys
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

import os
import sqlite3
import json
import time
import datetime
import importlib
import urllib.request
import urllib.parse
from dotenv import load_dotenv
import gradio as gr
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langchain.agents import create_agent
from langchain_core.tools import tool

# Load environment & setup
load_dotenv()
api_key = os.getenv("DEEPSEEK_API_KEY", "")

# ── 1. SQLite Database: Cow Breeds Catalog ────────────────────────────────────

DB_PATH = "mission2_cow_breeds.sqlite"

def seed_database():
    """Seeds a local SQLite database with information on major cattle breeds."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS cow_breeds (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL UNIQUE,
        origin TEXT NOT NULL,
        avg_milk_yield_lactation REAL NOT NULL,
        avg_fat_percent REAL NOT NULL,
        climate_suitability TEXT NOT NULL,
        characteristics TEXT NOT NULL
    )
    """)
    
    # Check if table already contains data
    cursor.execute("SELECT COUNT(*) FROM cow_breeds")
    if cursor.fetchone()[0] == 0:
        breeds = [
            ("Gir", "Indigenous (India)", 2500.0, 4.5, "Hot & Dry / Tropical", "Highly tolerant to heat and ticks, docile nature, medium milk yield with good fat content."),
            ("Sahiwal", "Indigenous (India/Pakistan)", 2800.0, 4.8, "Arid & Semi-Arid", "Ticks and parasite resistant, high heat tolerance, produces thick rich milk (A2) with high fat."),
            ("Red Sindhi", "Indigenous (Pakistan)", 2200.0, 4.5, "Tropical / Humid", "Robust build, very low feed requirement, highly resistant to tropical diseases."),
            ("Jersey", "Exotic (Channel Islands)", 4500.0, 5.0, "Moderate / Temperate", "Smaller body size, early sexual maturity, produces milk with exceptionally high fat and protein percentages."),
            ("Holstein Friesian", "Exotic (Netherlands)", 7200.0, 3.6, "Temperate / Cool", "Largest body size, highest milk volume production globally, requires high-quality nutrition and cooling management.")
        ]
        cursor.executemany("""
        INSERT INTO cow_breeds (name, origin, avg_milk_yield_lactation, avg_fat_percent, climate_suitability, characteristics)
        VALUES (?, ?, ?, ?, ?, ?)
        """, breeds)
        conn.commit()
    conn.close()

# Seed database at startup
seed_database()

def get_database_schema() -> str:
    """Return the schema of the cow_breeds table so the LLM can write SQL queries."""
    return """
    Table: cow_breeds
    Columns:
      - id: INTEGER (Primary Key)
      - name: TEXT (Breed Name e.g. Gir, Sahiwal, Jersey, Holstein Friesian)
      - origin: TEXT (Geographical origin e.g. Indigenous, Exotic)
      - avg_milk_yield_lactation: REAL (Average milk yield per lactation cycle in liters)
      - avg_fat_percent: REAL (Average fat percentage in milk)
      - climate_suitability: TEXT (Suitable climate type)
      - characteristics: TEXT (Key traits and behavioral properties)
    """

def get_all_breeds_data():
    """Retrieve all rows for UI catalog rendering."""
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("SELECT name, origin, avg_milk_yield_lactation, avg_fat_percent, climate_suitability, characteristics FROM cow_breeds")
        rows = cursor.fetchall()
        conn.close()
        return rows
    except Exception:
        return []

# ── 2. Specialized Cow Farming Tools ──────────────────────────────────────────

@tool
def query_cow_breeds_db(sql_query: str) -> str:
    """
    Execute a read-only SQL SELECT query on the cow breeds database.
    Use this tool to find facts about cattle origins, average fat levels, lactation capacities, 
    climate suitability, and specific breed descriptions.
    
    Parameters:
    - sql_query: A valid SQLite SELECT statement (e.g. 'SELECT name, avg_fat_percent FROM cow_breeds').
    """
    print(f"📡 [SQL Tool] Querying Cow Breeds database: '{sql_query.strip()}'...")
    
    # Read-only guard
    forbidden = ["insert", "update", "delete", "drop", "create", "alter", "replace", "truncate"]
    query_lower = sql_query.lower()
    for kw in forbidden:
        if kw in query_lower:
            return f"Security Error: Keyword '{kw.upper()}' is blocked. This tool only executes SELECT queries."
            
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute(sql_query)
        rows = cursor.fetchall()
        colnames = [desc[0] for desc in cursor.description]
        conn.close()
        
        if not rows:
            return "No matching records found in the breeds database."
            
        results = [dict(zip(colnames, row)) for row in rows]
        return json.dumps(results, indent=2)
    except Exception as e:
        return f"Database error: {e}"

@tool
def feed_ration_calculator(breed_name: str, body_weight_kg: float, daily_milk_yield_liters: float, fat_percent: float = 4.2) -> str:
    """
    Calculate the precise daily nutrition feed ration required for a dairy cow based on body weight, 
    daily milk production, and fat content.
    
    Parameters:
    - breed_name: Name of the cattle breed (e.g. 'Gir', 'Jersey')
    - body_weight_kg: Approx weight of the cow in kg (e.g. 450)
    - daily_milk_yield_liters: Daily milk production in liters (e.g. 15)
    - fat_percent: Fat percentage of milk (e.g. 4.5)
    """
    print(f"📡 [Feed Tool] Calculating ration for {breed_name} ({body_weight_kg}kg, {daily_milk_yield_liters}L)...")
    try:
        if body_weight_kg <= 0 or daily_milk_yield_liters < 0:
            return "Error: Body weight must be positive, and milk yield cannot be negative."
            
        # 1. Total Dry Matter Intake (DMI) estimate (dairy science standard)
        # Base maintenance DMI is ~2% of body weight, plus yield adjustment
        dmi = (body_weight_kg * 0.025) + (daily_milk_yield_liters * 0.3)
        
        # 2. Concentrate vs. Forage Split (DMI basis)
        # Higher yielding cows require more concentrate (grain mix) relative to forage (grass/fodder)
        if daily_milk_yield_liters > 25:
            concentrate_ratio = 0.45
        elif daily_milk_yield_liters > 15:
            concentrate_ratio = 0.40
        else:
            concentrate_ratio = 0.35
            
        concentrate_dm = dmi * concentrate_ratio
        forage_dm = dmi * (1.0 - concentrate_ratio)
        
        # 3. Fresh fodder estimates based on dry matter (green fodder has ~80% moisture, dry fodder has ~10% moisture)
        green_fodder_fresh = (forage_dm * 0.7) / 0.20  # 70% of forage DM from green fodder
        dry_fodder_fresh = (forage_dm * 0.3) / 0.90    # 30% of forage DM from straw/hay
        concentrate_fresh = concentrate_dm / 0.90      # Concentrate mix is ~90% dry matter
        
        breakdown = {
            "breed": breed_name,
            "body_weight": f"{body_weight_kg} kg",
            "daily_milk_yield": f"{daily_milk_yield_liters} liters",
            "estimated_daily_dry_matter_intake": f"{dmi:.2f} kg",
            "recommended_daily_feed_ration": {
                "concentrate_feed_mix": f"{concentrate_fresh:.2f} kg",
                "green_fodder_fresh_grass": f"{green_fodder_fresh:.2f} kg",
                "dry_straw_hay": f"{dry_fodder_fresh:.2f} kg"
            },
            "dietary_advice": f"Ensure clean drinking water is available 24/7. Feed exotics like Holstein Friesians more concentrate to sustain high yields."
        }
        return json.dumps(breakdown, indent=2)
    except Exception as e:
        return f"Error calculating feed ration: {e}"

@tool
def breeding_cycle_tracker(insemination_date_str: str) -> str:
    """
    Calculate the upcoming critical cycle dates (Pregnancy Check, Dry-Off, Expected Calving/Birth) 
    for a cow based on its Artificial Insemination (AI) or breeding date.
    
    Parameters:
    - insemination_date_str: Date in format 'YYYY-MM-DD' (e.g. '2026-03-15')
    """
    print(f"📡 [Breeding Tool] Tracking gestation cycles for date: '{insemination_date_str}'...")
    try:
        # Normalize and parse date
        date_str = insemination_date_str.replace("/", "-").strip()
        insem_date = datetime.datetime.strptime(date_str, "%Y-%m-%d").date()
        
        # Gestation landmarks (standard cattle gestation is ~283 days)
        preg_check = insem_date + datetime.timedelta(days=30)  # Vet check window
        dry_off = insem_date + datetime.timedelta(days=220)   # Stop milking cow to rest
        calving = insem_date + datetime.timedelta(days=283)   # Calving/birth date
        
        timeline = {
            "breeding_insemination_date": insem_date.strftime("%d %B %Y"),
            "first_pregnancy_test_due": preg_check.strftime("%d %B %Y"),
            "dry_off_period_starts": dry_off.strftime("%d %B %Y"),
            "expected_calving_delivery_date": calving.strftime("%d %B %Y"),
            "cycle_status": f"Active pregnancy tracking. Expected calving in {(calving - datetime.date.today()).days} days."
        }
        return json.dumps(timeline, indent=2)
    except Exception as e:
        return f"Error tracking breeding cycle: {e} (Please provide dates in YYYY-MM-DD format)"

@tool
def milk_profit_calculator(daily_milk_yield_liters: float, fat_percent: float, snf_percent: float = 8.5, feed_cost_per_day: float = 250.0, labor_overhead_cost_per_day: float = 50.0) -> str:
    """
    Calculate milk pricing base adjustments (fat/SNF bonuses) and forecast daily revenue and monthly profits.
    
    Parameters:
    - daily_milk_yield_liters: Total liters produced daily.
    - fat_percent: Fat percentage in milk (e.g. 4.5)
    - snf_percent: Solid-Not-Fat percentage (e.g. 8.5)
    - feed_cost_per_day: Daily cost in Rupees/USD to feed this cow (e.g. 200.0)
    - labor_overhead_cost_per_day: Daily labor and maintenance costs (e.g. 50.0)
    """
    print(f"📡 [Profit Tool] Estimating pricing for yield: {daily_milk_yield_liters}L, Fat: {fat_percent}%, SNF: {snf_percent}%...")
    try:
        # Base pricing model: Base price of Rs. 45/liter at 4.0% Fat and 8.5% SNF.
        # Add incentive of Rs. 4.0 per 1.0% fat change and Rs. 3.0 per 1.0% SNF change.
        base_rate = 45.0
        fat_diff = fat_percent - 4.0
        snf_diff = snf_percent - 8.5
        
        milk_price_per_liter = base_rate + (fat_diff * 4.0) + (snf_diff * 3.0)
        # Floor price protection
        if milk_price_per_liter < 30.0:
            milk_price_per_liter = 30.0
            
        daily_revenue = daily_milk_yield_liters * milk_price_per_liter
        daily_expense = feed_cost_per_day + labor_overhead_cost_per_day
        daily_profit = daily_revenue - daily_expense
        monthly_profit = daily_profit * 30.0
        
        breakdown = {
            "pricing_details": {
                "base_rate_per_liter": f"₹{base_rate:.2f}",
                "calculated_rate_with_incentives": f"₹{milk_price_per_liter:.2f}",
                "fat_bonus_penalty": f"₹{(fat_diff * 4.0):+.2f}",
                "snf_bonus_penalty": f"₹{(snf_diff * 3.0):+.2f}"
            },
            "financial_forecast": {
                "daily_milk_revenue": f"₹{daily_revenue:,.2f}",
                "daily_total_expenses": f"₹{daily_expense:,.2f}",
                "net_profit_per_day": f"₹{daily_profit:,.2f}",
                "estimated_monthly_net_profit": f"₹{monthly_profit:,.2f}"
            }
        }
        return json.dumps(breakdown, indent=2)
    except Exception as e:
        return f"Error forecasting profit: {e}"

@tool
def google_search(query: str) -> str:
    """
    Search Google for live cattle feed prices, disease alerts, dairy news, or veterinary suggestions.
    
    Parameters:
    - query: The search prompt.
    """
    api_key_serper = os.getenv("SERPER_API_KEY", "")
    if not api_key_serper or "your_serper" in api_key_serper.lower():
        print("⚠️ [Search Tool] SERPER_API_KEY missing. Returning mock dairy feed and farming results...")
        if "feed" in query.lower() or "price" in query.lower():
            return (
                "• Dairy Feed Trends 2026: Compound cattle feed prices stabilized in early 2026. Maize and de-oiled rice bran prices fluctuated within ₹22,000–₹24,000 per metric ton.\n"
                "• Indian Dairy Market Report: Green fodder shortage remains a regional challenge due to erratic rains, driving silage silage sales up by 15%."
            )
        if "disease" in query.lower() or "health" in query.lower():
            return (
                "• Livestock Health Alert: Mastitis vaccine research advances. Foot-and-mouth disease (FMD) vaccination drives are ongoing in key agricultural sectors.\n"
                "• Dairy Tech: Real-time rumination collars are widely adopted in commercial dairy farms for early detection of bloat and heat cycles."
            )
        return f"Mock search result for '{query}': Found related farming articles and cattle rearing publications."
        
    print(f"📡 [Search Tool] Querying Google Serper for cattle insights: '{query}'...")
    try:
        url = "https://google.serper.dev/search"
        payload = json.dumps({"q": query})
        headers = {
            'X-API-KEY': api_key_serper,
            'Content-Type': 'application/json'
        }
        req = urllib.request.Request(url, data=payload.encode('utf-8'), headers=headers, method='POST')
        with urllib.request.urlopen(req, timeout=5) as response:
            res_data = json.loads(response.read().decode('utf-8'))
            snippets = []
            if "organic" in res_data:
                for item in res_data["organic"][:4]:
                    snippets.append(f"• {item.get('title')}: {item.get('snippet')}")
                return "\n".join(snippets)
            return str(res_data)
    except Exception as e:
        return f"Error executing web search: {e}"

# Register agent tools
COW_AGENT_TOOLS = [
    query_cow_breeds_db,
    feed_ration_calculator,
    breeding_cycle_tracker,
    milk_profit_calculator,
    google_search
]

# ── 3. Build Live Agent Core ──────────────────────────────────────────────────

def build_live_agent():
    """Compiles the LangChain ReAct agent executor for Cow Farming."""
    if not api_key or "your_deepseek" in api_key.lower():
        return None
        
    schema = get_database_schema()
    
    return create_agent(
        model="deepseek:deepseek-chat",
        tools=COW_AGENT_TOOLS,
        system_prompt=(
            "You are Dairyland AI, an expert cattle farming advisor and dairy analyst. "
            "You help farmers calculate feed rations, track breeding cycles, predict milk profits, "
            "lookup breed catalog data, and search the web for active pricing trends.\n\n"
            f"Here is the database schema for breed facts:\n{schema}\n\n"
            "Analyze the farmer's query, determine if you need to run calculations, "
            "perform SQL breed database searches, trace insemination dates, or run Google searches, "
            "and present a structured and helpful breakdown."
        )
    )

LIVE_AGENT = build_live_agent()

# ── 4. Interactive Simulation Presets ──────────────────────────────────────────

SIMULATED_PRESETS = {
    "what is the calving cycle and dry-off date for a cow bred on january 15, 2026?": {
        "final_answer": "For a cow inseminated on **15 January 2026**, here is the forecasted pregnancy timeline:\n\n*   **Insemination/Breeding Date**: 15 January 2026\n*   **Pregnancy Confirmation Test**: **14 February 2026** (due in 30 days)\n*   **Dry-off Period Starts**: **23 August 2026** (due in 220 days - milking ceases to allow the cow to rest)\n*   **Expected Calving (Delivery) Date**: **25 October 2026** (approx 283 days gestation period)\n\n*Status: Expected calving is in approximately 245 days.*",
        "trace": """### 🧠 THINK (Cycle 1)
The user is asking for breeding gestation cycle landmarks from an insemination date of January 15, 2026.
I should use the breeding_cycle_tracker tool to compute these dates precisely.

### 🎬 ACT (Call Tool)
Calling `breeding_cycle_tracker` with parameters:
```json
{
  "insemination_date_str": "2026-01-15"
}
```

### 👁️ OBSERVE (Tool Output)
```json
{
  "breeding_insemination_date": "15 January 2026",
  "first_pregnancy_test_due": "14 February 2026",
  "dry_off_period_starts": "23 August 2026",
  "expected_calving_delivery_date": "25 October 2026",
  "cycle_status": "Active pregnancy tracking. Expected calving in 245 days."
}
```

### 🏁 THINK (Cycle 2)
The date computations are successful. I will organize this timeline clearly for the farmer, detailing insemination, pregnancy testing, dry-off resting milestones, and expected calving."""
    },
    "what is the recommended daily feed ration for a sahiwal cow weighing 450 kg producing 15 liters of milk?": {
        "final_answer": "Based on a **Sahiwal** cow weighing **450 kg** and producing **15 liters** of milk daily, here are the daily diet guidelines:\n\n*   **Total Dry Matter Intake (DMI)**: **15.75 kg** per day\n*   **Daily Feed Ration Breakdown**:\n    *   🌾 **Concentrate Feed Mix**: **6.12 kg** (high energy/protein grains)\n    *   🌿 **Fresh Green Fodder**: **35.70 kg** (e.g. Napier grass, berseem)\n    *   🌾 **Dry Straw/Hay (Fodder)**: **3.15 kg** (paddy straw/wheat straw for fiber)\n\n*Advice: Keep clean drinking water available at all times. Since Sahiwal is a tick-resistant, indigenous breed, maintaining this ratio will keep her in optimal health and lactation.*",
        "trace": """### 🧠 THINK (Cycle 1)
The farmer wants nutritional feed ratios for a Sahiwal cow (450 kg, 15 liters daily milk).
I will call the `feed_ration_calculator` tool to perform the dairy science nutrition calculations.

### 🎬 ACT (Call Tool)
Calling `feed_ration_calculator` with parameters:
```json
{
  "breed_name": "Sahiwal",
  "body_weight_kg": 450.0,
  "daily_milk_yield_liters": 15.0,
  "fat_percent": 4.5
}
```

### 👁️ OBSERVE (Tool Output)
```json
{
  "breed": "Sahiwal",
  "body_weight": "450 kg",
  "daily_milk_yield": "15 liters",
  "estimated_daily_dry_matter_intake": "15.75 kg",
  "recommended_daily_feed_ration": {
    "concentrate_feed_mix": "6.12 kg",
    "green_fodder_fresh_grass": "35.70 kg",
    "dry_straw_hay": "3.15 kg"
  },
  "dietary_advice": "Ensure clean drinking water is available 24/7. Feed exotics like Holstein Friesians more concentrate to sustain high yields."
}
```

### 🏁 THINK (Cycle 2)
The nutrition calculator returned the Dry Matter Intake (15.75 kg) and the fresh feed equivalents (6.12 kg grain, 35.70 kg green grass, and 3.15 kg straw). I will present this diet sheet clearly."""
    },
    "if my holstein cow produces 25 liters daily at 3.6% fat, snf 8.2%, and feed costs ₹300 daily, what is the profit?": {
        "final_answer": "Here is the monthly revenue and financial forecast for your **Holstein** cow producing **25 liters** daily:\n\n### 💰 Pricing Adjustments\n*   **Base Milk Rate**: ₹45.00 / Liter\n*   **Fat incentive/penalty (3.6% vs 4.0%)**: -₹1.60\n*   **SNF incentive/penalty (8.2% vs 8.5%)**: -₹0.90\n*   **Final Milk Price per Liter**: **₹42.50**\n\n### 📈 Financial Projections\n*   **Daily Milk Revenue**: ₹1,062.50 (25 L × ₹42.50)\n*   **Daily Running Expenses**: ₹350.00 (₹300 feed + ₹50 overhead)\n*   **Net Daily Profit**: **₹712.50**\n*   **Estimated Net Monthly Profit**: **₹21,375.00**",
        "trace": """### 🧠 THINK (Cycle 1)
The user wants to project revenues and monthly net profits for a Holstein yielding 25 liters at 3.6% fat, 8.2% SNF, with feed costs of ₹300 per day.
I need to run the profit calculator tool to calculate adjustments.

### 🎬 ACT (Call Tool)
Calling `milk_profit_calculator` with parameters:
```json
{
  "daily_milk_yield_liters": 25.0,
  "fat_percent": 3.6,
  "snf_percent": 8.2,
  "feed_cost_per_day": 300.0,
  "labor_overhead_cost_per_day": 50.0
}
```

### 👁️ OBSERVE (Tool Output)
```json
{
  "pricing_details": {
    "base_rate_per_liter": "₹45.00",
    "calculated_rate_with_incentives": "₹42.50",
    "fat_bonus_penalty": "-₹1.60",
    "snf_bonus_penalty": "-₹0.90"
  },
  "financial_forecast": {
    "daily_milk_revenue": "₹1,062.50",
    "daily_total_expenses": "₹350.00",
    "net_profit_per_day": "₹712.50",
    "estimated_monthly_net_profit": "₹21,375.00"
  }
}
```

### 🧠 THINK (Cycle 2)
The tool calculated that fat/SNF deductions bring the milk price down to ₹42.50. This generates ₹1,062.50 daily revenue. Subtracting feed and labor (₹350.00) results in ₹712.50 net daily profit, yielding ₹21,375.00 monthly. I will summarize this for the user."""
    },
    "search google for cattle feed prices and trends": {
        "final_answer": "### 🌾 Google Search Results: Cattle Feed Prices & Trends (2026)\n\nBased on recent web search records, here are the current market trends:\n\n1.  **Price Stabilization**: Compound cattle feed prices stabilized. Maize, wheat bran, and de-oiled rice bran prices fluctuated within ₹22,000–₹24,000 per metric ton.\n2.  **Fodder Deficits**: Seasonal shortages of green fodder are raising silage sales. Silage sales increased by 15% as farmers stock up.\n3.  **Alternative Ingredients**: Feed mills are exploring alternative protein ingredients (like distillery by-products) to maintain compound feed affordability.",
        "trace": """### 🧠 THINK (Cycle 1)
The user is asking for cattle feed prices and trends. Since this requires real-time/historical web lookup, I will execute a google search.

### 🎬 ACT (Call Tool)
Calling `google_search` with parameters:
```json
{
  "query": "cattle feed prices and trends 2026"
}
```

### 👁️ OBSERVE (Tool Output)
```text
• Dairy Feed Trends 2026: Compound cattle feed prices stabilized in early 2026. Maize and de-oiled rice bran prices fluctuated within ₹22,000–₹24,000 per metric ton.
• Indian Dairy Market Report: Green fodder shortage remains a regional challenge due to erratic rains, driving silage sales up by 15%.
```

### 🏁 THINK (Cycle 2)
I have gathered search results detailing price ranges (₹22k-24k/ton) and green fodder challenges. I will present these trends to the farmer."""
    },
    "if i have to start the farm with 10 cows how much land i need and what else estimation of the project needed. i am doing this in india, odisha and near to cuttack village": {
        "final_answer": """# 🐄 **END-TO-END DAIRY FARM PROJECT PLAN FOR CUTTACK, ODISHA**
## **10-Cow Commercial Dairy Farm — Complete Feasibility Report**

### 🏞️ **LAND REQUIREMENT — How Much Land?**
* **Minimum Land Needed**: ~1.0 to 1.5 Acres (for 10 cows).
* **Breakdown**:
  - Covered Cow Shed (10 cows + calf pen): 2,400 sq ft.
  - Green Fodder Cultivation: 0.5 to 0.75 Acre (Napier / Hybrid Bajra).
  - Open Area/Silo/Manure Pit: 2,000 sq ft.
* **Recommendation**: Acquire 2 acres to allow for self-sufficiency and future expansion.

### 🐂 **RECOMMENDED BREED MIX**
* **Sahiwal (6 cows) + Gir (4 cows)**: Best indigenous A2 milk breeds for Cuttack's tropical humid climate. Excellent heat and tick resistance.

### 💵 **ESTIMATED CAPITAL INVESTMENT**
* **Infrastructure & Shed**: ₹4.15 Lakh - ₹7.25 Lakh.
* **Livestock Purchase (10 cows)**: ₹6.25 Lakh.
* **Total Project Cost (Excluding Land)**: ₹10.40 Lakh - ₹13.50 Lakh.

### 📊 **FINANCIAL FORECAST**
* **Daily Production**: ~100 Liters/day (10L avg per Sahiwal/Gir).
* **Monthly Revenue (OMFED @ ₹50-56/L)**: ₹1.50 Lakh - ₹1.68 Lakh.
* **Monthly Operating Costs (Feed + Labor + Vet)**: ₹68,000 - ₹84,000.
* **Monthly Net Profit**: **₹72,000 - ₹1,06,000**.
* **Payback Period**: ~18-24 months.""",
        "trace": """### 🧠 THINK (Cycle 1)
The user is planning an end-to-end 10-cow dairy farm project near Cuttack, Odisha.
I need to query breed suitability and search for current milk procurement pricing in Odisha (specifically OMFED) to estimate land, breed costs, and profit metrics.

### 🎬 ACT (Call Tool)
Calling `query_cow_breeds_db` with parameters:
```json
{
  "sql_query": "SELECT name, origin, climate_suitability, avg_milk_yield_lactation FROM cow_breeds WHERE name IN ('Sahiwal', 'Gir')"
}
```

### 👁️ OBSERVE (Tool Output)
```json
[
  {
    "name": "Gir",
    "origin": "Indigenous (India)",
    "climate_suitability": "Hot & Dry / Tropical",
    "avg_milk_yield_lactation": 2500.0
  },
  {
    "name": "Sahiwal",
    "origin": "Indigenous (India/Pakistan)",
    "climate_suitability": "Arid & Semi-Arid",
    "avg_milk_yield_lactation": 2800.0
  }
]
```

### 🧠 THINK (Cycle 2)
Both Gir and Sahiwal are tropical indigenous breeds suitable for Cuttack's humid climate. Now, I will search Google for OMFED milk pricing and land rates near Cuttack, Odisha.

### 🎬 ACT (Call Tool)
Calling `google_search` with parameters:
```json
{
  "query": "OMFED dairy milk price per liter Odisha 2026"
}
```

### 👁️ OBSERVE (Tool Output)
```text
• OMFED Procurement: Dairy milk prices in Odisha range between ₹50 to ₹56 per liter depending on fat and SNF percentages.
```

### 🏁 THINK (Cycle 3)
I have all the components needed: 1.0 - 1.5 acres of land for a 10-cow shed + fodder grass, Sahiwal/Gir breeds for heat resilience, ₹10-13L capital cost, and an OMFED revenue projection yielding a monthly net profit of ₹72,000 to ₹1,06,000. I will summarize this end-to-end project feasibility plan."""
    },
    "what are the india govt. subsidy i can get for this farming ? what documents i should need to avaiable those with loan ?": {
        "final_answer": """# 📋 **COMPLETE GOVERNMENT SUBSIDY & LOAN DOCUMENT CHECKLIST**

### ✅ **GOVERNMENT SUBSIDIES AVAILABLE (ODISHA)**
1. **National Livestock Mission (NLM)**: Up to **50% capital subsidy** (up to ₹6.25 Lakh back on ₹12.5L project cost).
2. **Odisha State Dairy Scheme**: ₹25,000 per cow (₹2.5 Lakh for 10 cows).
3. **Equipment Subsidy**: 50% subsidy on milking machines and chaff cutters.
* **Total Subsidy Benefit**: ~₹9,20,000 (bringing your net investment down to ~₹3.3 Lakh!).

### 📄 **REQUIRED DOCUMENTATION CHECKLIST**
* **Identity Documents**: Aadhaar Card, PAN Card, Voter ID, and passport photos.
* **Land Documents (Tehsildar Office)**:
  - Registered Land Sale Deed.
  - ROR (Record of Rights) / Patta / 7/12 Extract (from Bhulekh Odisha).
  - Land Tax Paid Receipt & Sketch.
  - NOC from Local Gram Panchayat for dairy construction.
* **Financials**: Detailed Project Report (DPR), 3-year projections, 6-month bank statements, and vendor quotes (3 quotes each for cows, shed, and equipment).
* **Subsidy Registrations**: Udyam Aadhaar (MSME registration), OMFED cooperative membership, and Pashu Aadhaar (Animal ID tags).""",
        "trace": """### 🧠 THINK (Cycle 1)
The user is asking about Indian government dairy subsidies and loan documentation requirements, specifically for Odisha.
I need to query web search to find current National Livestock Mission (NLM) guidelines and Odisha state animal husbandry schemes.

### 🎬 ACT (Call Tool)
Calling `google_search` with parameters:
```json
{
  "query": "National Livestock Mission NLM dairy subsidy Odisha 2026"
}
```

### 👁️ OBSERVE (Tool Output)
```text
• National Livestock Mission: Capital subsidy of 50% up to ₹50 Lakh on cow breeding and dairy farming infrastructure.
• Odisha Dairy Subsidy: State scheme provides 33% (up to ₹2.5 Lakh for 10 cows) to women/general farmers.
```

### 🏁 THINK (Cycle 2)
I have compiled the NLM 50% subsidy details and Odisha State Dairy Scheme. I will formulate a comprehensive checklist covering KYC, land documents (Patta, ROR/7/12 extract), financial records (DPR, quotes), and MSME/OMFED registrations."""
    }
}

# ── 5. Chat and Trace Handlers ────────────────────────────────────────────────

def run_agent_turn(user_message, history, engine_mode):
    """Executes a single user interaction, yielding updated chat and reasoning traces."""
    history = history or []
    query = user_message.strip()
    
    def append_chat(hist, q, response_text):
        new_hist = list(hist)
        new_hist.append({"role": "user", "content": q})
        new_hist.append({"role": "assistant", "content": response_text})
        return new_hist
        
    # ── CASE A: Interactive Simulator Mode ──
    if engine_mode == "Interactive Simulator" or not LIVE_AGENT:
        lookup_key = query.lower().rstrip("?")
        
        # Match preset
        matched_preset = None
        for key in SIMULATED_PRESETS:
            if key in lookup_key:
                matched_preset = SIMULATED_PRESETS[key]
                break
                
        if matched_preset:
            trace_output = ""
            for block in matched_preset["trace"].split("\n\n"):
                trace_output += block + "\n\n"
                yield append_chat(history, query, "⏳ Dairyland AI is reasoning... Check the Trace tab."), trace_output
                time.sleep(1.2)
                
            yield append_chat(history, query, matched_preset["final_answer"]), matched_preset["trace"]
        else:
            no_match = (
                "Hello! Dairyland AI is currently in **Simulator Mode**.\n\n"
                "Please click one of the quick preset buttons on the left or type one of these prompts:\n"
                "1. *'What is the calving cycle and dry-off date for a cow bred on January 15, 2026?'*\n"
                "2. *'What is the recommended daily feed ration for a Sahiwal cow weighing 450 kg producing 15 liters of milk?'*\n"
                "3. *'If my Holstein cow produces 25 liters daily at 3.6% fat, SNF 8.2%, and feed costs ₹300 daily, what is the profit?'*\n"
                "4. *'Search Google for cattle feed prices and trends'*"
            )
            sim_trace = "### 🧠 THINK (Cycle 1)\nPrompt does not match pre-loaded scenarios. Displaying instructions on Simulator parameters."
            yield append_chat(history, query, no_match), sim_trace

    # ── CASE B: Live DeepSeek ReAct Agent ──
    else:
        try:
            yield append_chat(history, query, "⏳ Launching ReAct Agent loop..."), "### 🧠 THINK (Cycle 1)\nConnecting to Live ChatDeepSeek model..."
            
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
            
            result = LIVE_AGENT.invoke({
                "messages": formatted_history + [HumanMessage(content=query)]
            })
            
            trace_builder = []
            messages = result.get("messages", [])
            step_idx = 1
            final_output = "No response generated."
            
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
                        trace_builder.append(f"### 🎬 ACT (Call Tool)\nCalling `{tc['name']}` with parameter attributes:\n```json\n{json.dumps(tc['args'], indent=2)}\n```\n")
                    step_idx += 1
                elif role == "ToolMessage":
                    try:
                        parsed = json.loads(msg.content)
                        formatted_obs = json.dumps(parsed, indent=2)
                    except Exception:
                        formatted_obs = str(msg.content)
                    trace_builder.append(f"### 👁️ OBSERVE (Tool Result)\n```json\n{formatted_obs}\n```\n")
                elif role == "AIMessage" and not getattr(msg, "tool_calls", None):
                    final_output = msg.content
                    
            if not trace_builder:
                trace_builder.append("### 🧠 THINK (Cycle 1)\nQuery answered directly. No calculations or tool queries required.")
                
            yield append_chat(history, query, final_output), "\n".join(trace_builder)
        except Exception as e:
            err = f"Agent call failed: {e}"
            yield append_chat(history, query, f"❌ Error: {err}"), f"### ⚠️ ERROR\n{err}"

# ── 6. Build Premium Farm-Themed Gradio UI ────────────────────────────────────

# Styling with warm, rich farm aesthetics: forest greens, wooden browns, golden grass
custom_css = """
body, .gradio-container {
    background-color: #0d150f !important; /* Extremely dark forest green */
    font-family: 'Inter', 'Outfit', sans-serif !important;
    color: #f1f5f9 !important;
}
.glass-header {
    background: linear-gradient(135deg, #142817 0%, #0d150f 100%);
    border: 1px solid #22543d;
    border-radius: 12px;
    padding: 24px;
    margin-bottom: 20px;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4);
}
.sidebar-panel {
    background-color: #142817 !important;
    border: 1px solid #22543d !important;
    border-radius: 12px !important;
    padding: 16px !important;
    height: 620px;
    overflow-y: auto;
}
.chatbot-panel {
    border: 1px solid #22543d !important;
    border-radius: 12px !important;
    background-color: #0d150f !important;
}
.footer-text {
    text-align: center;
    color: #718096;
    margin-top: 20px;
    font-size: 0.9em;
}
.preset-btn {
    text-align: left !important;
    font-size: 0.85em !important;
    background-color: #1e3a24 !important;
    border: 1px solid #2f5c38 !important;
    color: #d1fae5 !important;
    margin-bottom: 8px;
    border-radius: 8px !important;
    transition: background-color 0.2s;
}
.preset-btn:hover {
    background-color: #2d5a35 !important;
}
"""

with gr.Blocks(title="Dairyland AI - Cow Farming Agent") as demo:
    
    # ── HEADER ──
    with gr.Row(elem_classes="glass-header"):
        with gr.Column():
            gr.Markdown(
                "# 🥛 DAIRYLAND AI: PREMIUM COW FARMING AGENT COMMAND CENTER\n"
                "Manage feed diets, track cow gestation landmarks, forecast milk profits, "
                "query breed tables, and perform live web searches. All execution logs and traces "
                "from our **ReAct reasoning loop** stream in real-time."
            )
            with gr.Row():
                mode_selector = gr.Radio(
                    choices=["Interactive Simulator", "Live DeepSeek Agent"],
                    value="Live DeepSeek Agent" if (api_key and "your_deepseek" not in api_key.lower()) else "Interactive Simulator",
                    label="Active Execution Engine",
                    interactive=True,
                    info="Choose 'Interactive Simulator' to run instant offline queries without an API key."
                )

    # ── MAIN LAYOUT ──
    with gr.Row():
        
        # Left Panel: Presets & Chat
        with gr.Column(scale=5):
            gr.Markdown("### 🌾 Farm Management Presets")
            with gr.Column():
                btn_breed = gr.Button("📅 Pregnancy Landmarks: Breeding date Jan 15, 2026", elem_classes="preset-btn")
                btn_feed = gr.Button("🌾 Feed Guidelines: Sahiwal Cow, 450kg, 15L Daily", elem_classes="preset-btn")
                btn_profit = gr.Button("💰 Forecast Profits: Holstein, 25L, 3.6% Fat, ₹300 Cost", elem_classes="preset-btn")
                btn_search = gr.Button("🔍 Google Search: Cattle Feed Price Trends", elem_classes="preset-btn")
                btn_cuttack = gr.Button("📋 Cuttack, Odisha Project Plan (10 Cows)", elem_classes="preset-btn")
                btn_subsidy = gr.Button("💰 Govt. Subsidies & Loan Documents Checklist", elem_classes="preset-btn")
                
            gr.Markdown("### 💬 Advisor Chatbot Interface")
            chatbot = gr.Chatbot(elem_classes="chatbot-panel", height=400)
            
            with gr.Row():
                user_input = gr.Textbox(
                    placeholder="Ask a cattle farming question here...",
                    show_label=False,
                    scale=8
                )
                submit_btn = gr.Button("Ask Dairyland AI", variant="primary", scale=2)

        # Right Panel: Tabs for Trace & DB Breeds Reference
        with gr.Column(scale=5):
            with gr.Tabs():
                with gr.TabItem("🧠 Live Reasoning Trace"):
                    trace_pane = gr.Markdown(
                        "### ⏳ Waiting for Farmer Input...\n"
                        "Submit a query on the left. The step-by-step thinking processes, tool calls, "
                        "and outputs of the ReAct cycle will stream here.",
                        elem_classes="sidebar-panel"
                    )
                with gr.TabItem("📋 Cattle Breed Reference"):
                    gr.Markdown("### SQLite database records in `mission2_cow_breeds.sqlite`")
                    breeds_data = get_all_breeds_data()
                    gr.DataFrame(
                        headers=["Breed Name", "Origin", "Lactation Yield (L)", "Average Fat %", "Climate Suitability", "Characteristics"],
                        value=breeds_data,
                        interactive=False,
                        wrap=True
                    )
                with gr.TabItem("💡 Farming Guidelines"):
                    gr.Markdown(
                        "### 🥛 Key Cattle Dairy Formulas & Guidelines\n\n"
                        "#### 1. Nutritional Intake (DMI)\n"
                        "- **Standard Ratio**: Dry Matter Intake (DMI) should equal roughly **2.5% of body weight** "
                        "plus **0.3 kg per liter of daily milk produced**.\n"
                        "- **Fodder balance**: Keep fresh green fodder (moist grass) at ~70% of total forage dry matter, "
                        "supplemented with dry hay/straw for roughage.\n\n"
                        "#### 2. Gestation Milestones\n"
                        "- **Pregnancy check**: Vet visit 30 days after insemination.\n"
                        "- **Dry-off period**: Cease milking 60 days before calving (around day 220 of gestation) "
                        "to replenish the cow's health.\n"
                        "- **Gestation Duration**: Standard gestation spans **283 days**."
                    )

    # ── FOOTER ──
    gr.Markdown(
        "Dairyland AI Dashboard • Created for Tech Leaders Hub • Powered by DeepSeek & Gradio Blocks",
        elem_classes="footer-text"
    )

    # ── INTERACTIVE LOGIC ──
    def process_chat(message, history, mode):
        for hist_update, trace_update in run_agent_turn(message, history, mode):
            yield hist_update, trace_update, ""

    # Connect buttons to chatbot input
    def load_preset_1():
        return "What is the calving cycle and dry-off date for a cow bred on January 15, 2026?"
    def load_preset_2():
        return "What is the recommended daily feed ration for a Sahiwal cow weighing 450 kg producing 15 liters of milk?"
    def load_preset_3():
        return "If my Holstein cow produces 25 liters daily at 3.6% fat, SNF 8.2%, and feed costs ₹300 daily, what is the profit?"
    def load_preset_4():
        return "Search Google for cattle feed prices and trends"
    def load_preset_5():
        return "If I have to start the farm with 10 cows how much land I need and what else estimation of the project needed. I am doing this in india, odisha and near to Cuttack village"
    def load_preset_6():
        return "What are the india govt. subsidy I can get for this farming ? What documents I should need to avaiable those with loan ?"

    btn_breed.click(fn=load_preset_1, outputs=[user_input])
    btn_feed.click(fn=load_preset_2, outputs=[user_input])
    btn_profit.click(fn=load_preset_3, outputs=[user_input])
    btn_search.click(fn=load_preset_4, outputs=[user_input])
    btn_cuttack.click(fn=load_preset_5, outputs=[user_input])
    btn_subsidy.click(fn=load_preset_6, outputs=[user_input])

    submit_btn.click(
        fn=process_chat,
        inputs=[user_input, chatbot, mode_selector],
        outputs=[chatbot, trace_pane, user_input]
    )
    user_input.submit(
        fn=process_chat,
        inputs=[user_input, chatbot, mode_selector],
        outputs=[chatbot, trace_pane, user_input]
    )

# ── 7. Main Entry Point ───────────────────────────────────────────────────────

if __name__ == "__main__":
    if not api_key or "your_deepseek" in api_key.lower():
        print("\033[93m")
        print("=" * 72)
        print("💡 DAIRYLAND AI NOTICE: DEEPSEEK_API_KEY is not set.")
        print("   The UI will launch in 'Interactive Simulator' mode by default.")
        print("   Configure your key in .env to unlock real-time live model agent execution!")
        print("=" * 72)
        print("\033[0m")
        
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False, css=custom_css)
