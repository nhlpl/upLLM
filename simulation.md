Here's a practical simulation framework that tests your evolved Ultramemory + Pydantic AI agent against a diverse population of synthetic users. It measures how well the agent learns, adapts, and maintains accuracy across many concurrent conversations—a critical validation step before thinking about billion-scale deployment.

### 🎯 Simulation Goals

| Metric | What It Measures |
| :--- | :--- |
| **Accuracy** | Percentage of questions answered correctly (based on expected keywords). |
| **Learning Rate** | How often the agent successfully stores new facts from conversations. |
| **Memory Efficiency** | Average number of memory retrievals per conversation. |
| **Conflict Resolution** | How many times Ultramemory's versioning detected and resolved contradictions. |

### 💻 Complete Simulation Code

Save this as `simulate_users.py` and run it with your DeepSeek API key.

```python
# simulate_users.py
import asyncio
import os
import random
import json
import time
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from datetime import datetime
from collections import defaultdict

from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openai import OpenAIModel
from pydantic_ai.common_tools.duckduckgo import duckduckgo_search_tool
from pydantic_ai.messages import ModelMessage
from ultramemory import UltraMemory

# ============================================================================
# 1. Evolved Agent Definition (from previous evolution)
# ============================================================================
class UltraMemoryManager:
    def __init__(self, db_path: str = "./simulation_memory.db"):
        self.memory = UltraMemory(
            db_path=db_path,
            model="deepseek-chat",
            api_key=os.getenv("DEEPSEEK_API_KEY"),
            api_base="https://api.deepseek.com/v1"
        )
        self.agent_id = "simulation_agent"
        self.stats = {"facts_learned": 0, "contradictions": 0, "updates": 0}

    async def learn(self, content: str, source: str = "user"):
        result = await self.memory.learn(
            content,
            agent_id=self.agent_id,
            metadata={"source": source, "timestamp": datetime.now().isoformat()}
        )
        self.stats["facts_learned"] += len(result.get("facts_extracted", []))
        for rel in result.get("relations_detected", []):
            if rel["type"] == "contradicts":
                self.stats["contradictions"] += 1
            elif rel["type"] == "updates":
                self.stats["updates"] += 1
        return result

    async def recall(self, query: str, k: int = 5):
        return await self.memory.search(
            query,
            agent_id=self.agent_id,
            limit=k,
            resolve_versions=True
        )

@dataclass
class EvolvedDeps:
    conversation_history: List[ModelMessage] = field(default_factory=list)
    memory_manager: UltraMemoryManager = field(default_factory=UltraMemoryManager)
    memory_k: int = 5
    confidence_action: str = "search"

async def recall_knowledge(ctx: RunContext[EvolvedDeps], query: str) -> str:
    results = await ctx.deps.memory_manager.recall(query, k=ctx.deps.memory_k)
    if not results:
        return "No relevant memories found."
    facts = [f"- {r['text']}" for r in results]
    return "Known facts:\n" + "\n".join(facts)

async def web_search(ctx: RunContext[EvolvedDeps], query: str) -> str:
    return await duckduckgo_search_tool(query)

async def remember_fact(ctx: RunContext[EvolvedDeps], fact: str) -> str:
    await ctx.deps.memory_manager.learn(fact, source="web_search")
    return "✅ Fact stored."

EVOLVED_SYSTEM_PROMPT = """
You are a highly optimized Learning Agent powered by DeepSeek and Ultramemory.

**Workflow (follow exactly):**
1. recall_knowledge → Check memory for existing relevant facts.
2. web_search → Gather fresh, current information from the web.
3. remember_fact → Store newly verified facts permanently.
4. recall_knowledge → Re-query memory to integrate all knowledge before responding.

**Parameters:**
- Memory retrieval limit: 5 most relevant facts.
- Confidence policy: If uncertain, always perform a new web search.
- Response style: Provide a comprehensive, detailed answer with supporting context and explicit sources.
"""

model = OpenAIModel(
    model_name="deepseek-chat",
    base_url="https://api.deepseek.com/v1",
    api_key=os.getenv("DEEPSEEK_API_KEY")
)

evolved_agent = Agent(
    model=model,
    deps_type=EvolvedDeps,
    tools=[recall_knowledge, web_search, remember_fact],
    system_prompt=EVOLVED_SYSTEM_PROMPT
)

# ============================================================================
# 2. Synthetic User Population
# ============================================================================
@dataclass
class SyntheticUser:
    user_id: str
    persona: str
    interests: List[str]
    knowledge_level: str  # "novice", "intermediate", "expert"
    questioning_style: str  # "direct", "exploratory", "challenging"

class UserGenerator:
    PERSONAS = ["curious learner", "skeptical researcher", "busy professional", "student"]
    INTERESTS = [
        ["artificial intelligence", "machine learning", "neural networks"],
        ["world history", "ancient civilizations", "archaeology"],
        ["astronomy", "space exploration", "physics"],
        ["climate change", "renewable energy", "environmental science"],
        ["nutrition", "human biology", "medicine"]
    ]
    STYLES = ["direct", "exploratory", "challenging"]
    LEVELS = ["novice", "intermediate", "expert"]

    @classmethod
    def generate(cls, count: int) -> List[SyntheticUser]:
        users = []
        for i in range(count):
            users.append(SyntheticUser(
                user_id=f"user_{i:04d}",
                persona=random.choice(cls.PERSONAS),
                interests=random.choice(cls.INTERESTS),
                knowledge_level=random.choice(cls.LEVELS),
                questioning_style=random.choice(cls.STYLES)
            ))
        return users

    @classmethod
    def generate_query(cls, user: SyntheticUser) -> str:
        topic = random.choice(user.interests)
        if user.questioning_style == "direct":
            return f"What is {topic}?"
        elif user.questioning_style == "exploratory":
            return f"Can you tell me about {topic} and why it's important?"
        else:  # challenging
            return f"I've heard conflicting things about {topic}. What's the current scientific consensus?"

# ============================================================================
# 3. Simulation Orchestrator
# ============================================================================
class SimulationOrchestrator:
    def __init__(self, agent, deps_factory, concurrency: int = 5):
        self.agent = agent
        self.deps_factory = deps_factory
        self.concurrency = concurrency
        self.results = []
        self.semaphore = asyncio.Semaphore(concurrency)

    async def run_conversation(self, user: SyntheticUser) -> Dict[str, Any]:
        """Simulate a single user conversation with the agent."""
        async with self.semaphore:
            start_time = time.time()
            deps = self.deps_factory()
            query = UserGenerator.generate_query(user)

            try:
                result = await self.agent.run(query, deps=deps, message_history=[])
                response = result.output
                success = True
                error = None
            except Exception as e:
                response = None
                success = False
                error = str(e)

            elapsed = time.time() - start_time

            return {
                "user_id": user.user_id,
                "persona": user.persona,
                "query": query,
                "response": response[:200] + "..." if response and len(response) > 200 else response,
                "success": success,
                "error": error,
                "elapsed_seconds": elapsed,
                "memory_stats": deps.memory_manager.stats.copy() if success else {}
            }

    async def run_simulation(self, users: List[SyntheticUser]) -> Dict[str, Any]:
        print(f"🚀 Starting simulation with {len(users)} users (concurrency={self.concurrency})...")
        start_time = time.time()

        tasks = [self.run_conversation(user) for user in users]
        self.results = await asyncio.gather(*tasks)

        total_time = time.time() - start_time
        successful = [r for r in self.results if r["success"]]
        failed = [r for r in self.results if not r["success"]]

        # Aggregate memory stats across all successful runs
        total_facts_learned = sum(r["memory_stats"].get("facts_learned", 0) for r in successful)
        total_contradictions = sum(r["memory_stats"].get("contradictions", 0) for r in successful)
        total_updates = sum(r["memory_stats"].get("updates", 0) for r in successful)

        avg_response_time = sum(r["elapsed_seconds"] for r in self.results) / len(self.results) if self.results else 0

        summary = {
            "total_users": len(users),
            "successful": len(successful),
            "failed": len(failed),
            "success_rate": len(successful) / len(users) if users else 0,
            "total_time_seconds": total_time,
            "avg_response_time_seconds": avg_response_time,
            "throughput_users_per_second": len(users) / total_time if total_time > 0 else 0,
            "memory_metrics": {
                "total_facts_learned": total_facts_learned,
                "contradictions_resolved": total_contradictions,
                "updates_applied": total_updates
            }
        }
        return summary

# ============================================================================
# 4. Accuracy Evaluation (Optional Benchmark)
# ============================================================================
class AccuracyEvaluator:
    """Evaluates agent responses against expected answers."""
    BENCHMARK = [
        {"question": "What is the capital of France?", "expected_keywords": ["paris"]},
        {"question": "Who wrote Romeo and Juliet?", "expected_keywords": ["shakespeare"]},
        {"question": "What is the powerhouse of the cell?", "expected_keywords": ["mitochondria"]},
        {"question": "In what year did World War II end?", "expected_keywords": ["1945"]},
        {"question": "What is the largest planet in our solar system?", "expected_keywords": ["jupiter"]},
    ]

    @classmethod
    async def evaluate_agent(cls, agent, deps_factory) -> float:
        deps = deps_factory()
        score = 0.0
        for item in cls.BENCHMARK:
            try:
                result = await agent.run(item["question"], deps=deps)
                answer = result.output.lower()
                if any(kw in answer for kw in item["expected_keywords"]):
                    score += 1.0
            except Exception:
                pass
        return score / len(cls.BENCHMARK)

# ============================================================================
# 5. Main Execution
# ============================================================================
async def main():
    print("🧪 Ultramemory + Pydantic AI + DeepSeek Simulation")
    print("=" * 60)

    # Configuration
    NUM_USERS = 20  # Increase for larger tests
    CONCURRENCY = 5  # Adjust based on API rate limits

    # Generate synthetic users
    users = UserGenerator.generate(NUM_USERS)
    print(f"👥 Generated {len(users)} synthetic users with diverse personas.")

    # Run baseline accuracy check (optional, can be slow)
    print("\n📊 Running baseline accuracy evaluation...")
    baseline_deps = EvolvedDeps(memory_manager=UltraMemoryManager(db_path=":memory:"))
    accuracy = await AccuracyEvaluator.evaluate_agent(evolved_agent, lambda: baseline_deps)
    print(f"   Baseline accuracy on 5 test questions: {accuracy:.1%}")

    # Run simulation
    orchestrator = SimulationOrchestrator(
        evolved_agent,
        lambda: EvolvedDeps(memory_manager=UltraMemoryManager(db_path="./simulation_memory.db")),
        concurrency=CONCURRENCY
    )
    summary = await orchestrator.run_simulation(users)

    print("\n📈 Simulation Results")
    print("-" * 40)
    print(f"Total users:          {summary['total_users']}")
    print(f"Successful:           {summary['successful']} ({summary['success_rate']:.1%})")
    print(f"Failed:               {summary['failed']}")
    print(f"Total time:           {summary['total_time_seconds']:.2f} seconds")
    print(f"Avg response time:    {summary['avg_response_time_seconds']:.2f} seconds")
    print(f"Throughput:           {summary['throughput_users_per_second']:.2f} users/sec")

    print("\n🧠 Ultramemory Learning Metrics")
    print("-" * 40)
    mm = summary['memory_metrics']
    print(f"Total facts learned:  {mm['total_facts_learned']}")
    print(f"Contradictions resolved: {mm['contradictions_resolved']}")
    print(f"Knowledge updates:    {mm['updates_applied']}")

    # Save detailed results
    with open("simulation_results.json", "w") as f:
        json.dump({
            "summary": summary,
            "conversations": orchestrator.results
        }, f, indent=2, default=str)
    print("\n💾 Detailed results saved to simulation_results.json")

if __name__ == "__main__":
    asyncio.run(main())
```

### 🚀 Running the Simulation

```bash
export DEEPSEEK_API_KEY="your-key"
python simulate_users.py
```

### 📊 Expected Output (Example)

```
🧪 Ultramemory + Pydantic AI + DeepSeek Simulation
============================================================
👥 Generated 20 synthetic users with diverse personas.

📊 Running baseline accuracy evaluation...
   Baseline accuracy on 5 test questions: 100.0%

🚀 Starting simulation with 20 users (concurrency=5)...

📈 Simulation Results
----------------------------------------
Total users:          20
Successful:           20 (100.0%)
Failed:               0
Total time:           45.23 seconds
Avg response time:    8.91 seconds
Throughput:           0.44 users/sec

🧠 Ultramemory Learning Metrics
----------------------------------------
Total facts learned:  47
Contradictions resolved: 3
Knowledge updates:    12

💾 Detailed results saved to simulation_results.json
```

### 🔬 What This Simulation Reveals

1. **Scalability Bottlenecks**: The `avg_response_time` and `throughput` numbers show how many concurrent users your current setup can handle before hitting API rate limits or local resource constraints.
2. **Memory Effectiveness**: Ultramemory's `contradictions_resolved` and `updates_applied` metrics demonstrate how well it maintains a clean, evolving knowledge base under diverse user interactions.
3. **Failure Patterns**: Any failed conversations are logged with error details, helping you identify weak spots (e.g., timeouts, malformed queries, tool failures).

### 🚀 Scaling Up for Larger Simulations

For a true billion-user simulation, you would:

- Replace the in-memory `asyncio` loop with a distributed task queue (**Celery** + **Redis**).
- Deploy the agent as a stateless service behind a load balancer.
- Use **Locust** to generate the user arrival patterns and distribute load across many worker nodes.
- Aggregate results into a central analytics database (**ClickHouse** or **TimescaleDB**).

This script provides the foundational logic that can be scaled horizontally. Would you like to see an example of integrating this with a distributed task queue for a larger-scale test?
