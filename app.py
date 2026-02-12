"""Adaptive Sentinel Router - Self-Healing AI Gateway CLI."""

import os
import sys

from api_client import ConcentrateClient
from router_engine import VectorRouter
from ui import SentinelConsole


def main():
    ui = SentinelConsole()
    ui.show_banner()

    # Auth check
    api_key = os.environ.get("CONCENTRATE_API_KEY")
    if not api_key:
        ui.show_auth_error()
        sys.exit(1)

    # Initialize components
    router = VectorRouter()
    router.load(status_callback=ui.show_init_status)

    client = ConcentrateClient(api_key)

    ui.show_init_status("Syncing model registry...")
    registry = client.refresh_model_registry()
    if registry:
        from router_engine.vector_store import update_tier_labels
        update_tier_labels(registry)

    ui.show_init_status("Connected to Concentrate AI gateway.")
    ui.show_init_complete()

    conversation_history = []

    try:
        while True:
            query = ui.get_input()
            if query.strip().lower() in ("quit", "exit", "q"):
                ui.show_goodbye(client.get_session_stats())
                break
            if not query.strip():
                continue

            # Step 1: Local intent classification
            with ui.show_thinking_spinner():
                result = router.classify(query)

            # Step 2: Check confidence - oracle fallback if needed
            if result.confidence < router.CONFIDENCE_THRESHOLD:
                with ui.show_learning_spinner():
                    classification = client.classify_intent(query)

                intent_name = classification.get("intent", "chat")
                tier = classification.get("tier", 1)

                # Active learning: update local index
                router.add_learned_intent(query, intent_name, tier)
                ui.show_learning_result(intent_name, tier)

                # Re-classify with updated index
                result = router.classify(query)
                result.learned = True

            ui.show_routing(result.intent, result.confidence, result.model_label, result.tier)

            # Step 3: Execute query via Concentrate AI
            conversation_history.append({"role": "user", "content": query})

            try:
                response = client.chat(model=result.model_id, messages=conversation_history, stream=False)
                ui.show_response(response["content"])
                conversation_history.append({"role": "assistant", "content": response["content"]})
            except Exception as e:
                # Failover to Tier 3
                ui.show_error(f"{e} — Failing over to Tier 3 (Llama)...")
                try:
                    fallback = client.chat(
                        model="llama-3.3-70b-instruct",
                        messages=conversation_history,
                        stream=False,
                    )
                    ui.show_response(fallback["content"])
                    conversation_history.append({"role": "assistant", "content": fallback["content"]})
                except Exception as e2:
                    ui.show_error(f"All models failed: {e2}")
                    conversation_history.pop()  # Remove unanswered user message

            # Step 4: Show stats
            ui.show_stats(client.get_session_stats())

    except KeyboardInterrupt:
        ui.show_goodbye(client.get_session_stats())
    finally:
        client.close()


if __name__ == "__main__":
    main()
