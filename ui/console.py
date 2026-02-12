"""Rich CLI console for the Adaptive Sentinel Router."""

from prompt_toolkit import prompt as pt_prompt
from prompt_toolkit.formatted_text import HTML
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.spinner import Spinner
from rich.table import Table
from rich.text import Text
from rich.theme import Theme

THEME = Theme({
    "info": "cyan",
    "success": "green",
    "warning": "yellow",
    "error": "bold red",
    "router": "bold magenta",
    "learning": "bold yellow",
    "tier1": "green",
    "tier2": "blue",
    "tier3": "dim white",
})

BANNER = r"""
[bold cyan]╔═══════════════════════════════════════════════════╗
║         Adaptive Sentinel Router v1.1             ║
║         Self-Healing AI Gateway                   ║
╚═══════════════════════════════════════════════════╝[/bold cyan]
"""


class SentinelConsole:
    """Rich-powered console UI for the Sentinel Router."""

    def __init__(self):
        self.console = Console(theme=THEME)

    def show_banner(self):
        """Display the startup banner."""
        self.console.print(BANNER)

    def show_init_status(self, message: str):
        """Display an initialization status message."""
        self.console.print(f"  [dim]▸[/dim] {message}")

    def show_init_complete(self):
        """Display initialization complete message."""
        self.console.print()
        self.console.print("  [success]✓ Router initialized. Type your query or 'quit' to exit.[/success]")
        self.console.print()

    def show_auth_error(self):
        """Display authentication error."""
        self.console.print(Panel(
            "[error]CONCENTRATE_API_KEY not found![/error]\n\n"
            "Set it with:\n"
            "  [dim]export CONCENTRATE_API_KEY=your_key_here[/dim]",
            title="Authentication Error",
            border_style="red",
        ))

    def get_input(self) -> str:
        """Get user input with a styled prompt. Uses prompt_toolkit so Cmd+Delete only clears user text."""
        try:
            return pt_prompt(HTML('<b><ansigreen>▶ You:</ansigreen></b> '))
        except (EOFError, KeyboardInterrupt):
            return "quit"

    def show_routing(self, intent: str, confidence: float, model_label: str, tier: int):
        """Display routing decision."""
        tier_style = f"tier{tier}"
        conf_pct = f"{confidence:.0%}"

        self.console.print(
            f"  [router]⟁ Router:[/router] Intent: [bold]'{intent}'[/bold] "
            f"(Confidence: {conf_pct}) → Routing to [{tier_style}]{model_label}[/{tier_style}]"
        )
        self.console.print()

    def show_thinking_spinner(self):
        """Return a Live context with a thinking spinner."""
        spinner = Spinner("dots", text="[info]Analyzing intent locally...[/info]")
        return Live(spinner, console=self.console, transient=True)

    def show_learning_spinner(self):
        """Return a Live context with a learning spinner."""
        spinner = Spinner("dots", text="[learning]Confidence low. Asking Teacher (Concentrate AI)...[/learning]")
        return Live(spinner, console=self.console, transient=True)

    def show_learning_result(self, intent: str, tier: int):
        """Display the result of the oracle/teacher classification."""
        self.console.print(
            f"  [learning]⟁ Learned:[/learning] Teacher classified as [bold]'{intent}'[/bold] "
            f"(Tier {tier}). Index updated for future queries."
        )

    def show_generating_spinner(self):
        """Return a Live context with a generating spinner."""
        spinner = Spinner("dots", text="[info]Generating response...[/info]")
        return Live(spinner, console=self.console, transient=True)

    def stream_response(self, chunks):
        """Stream response chunks to the console, then render as markdown."""
        collected = []
        self.console.print("  [bold cyan]◆ Sentinel:[/bold cyan]")
        self.console.print()

        for chunk in chunks:
            collected.append(chunk)
            self.console.print(chunk, end="", highlight=False)

        full_response = "".join(collected)
        # Clear the raw streamed text and re-render as markdown
        self.console.print()
        return full_response

    def show_response(self, content: str):
        """Display a non-streamed response as markdown."""
        self.console.print("  [bold cyan]◆ Sentinel:[/bold cyan]")
        self.console.print()
        md = Markdown(content)
        self.console.print(Panel(md, border_style="cyan", padding=(1, 2)))

    def show_stats(self, stats: dict):
        """Display session statistics footer."""
        table = Table(show_header=False, box=None, padding=(0, 2))
        table.add_column("Metric", style="dim")
        table.add_column("Value", style="bold")

        table.add_row("Tokens (in/out)", f"{stats['total_input_tokens']:,} / {stats['total_output_tokens']:,}")
        table.add_row("Session Cost", f"${stats['total_cost']:.4f}")
        table.add_row("Claude-Only Cost", f"${stats['claude_only_cost']:.4f}")

        savings = stats.get("savings_pct", 0)
        savings_style = "green" if savings > 0 else "red"
        table.add_row("Savings", f"[{savings_style}]{savings:.1f}%[/{savings_style}]")
        table.add_row("Requests", str(stats["requests"]))

        self.console.print()
        self.console.print(Panel(table, title="[dim]Session Stats[/dim]", border_style="dim", padding=(0, 1)))
        self.console.print()

    def show_error(self, message: str):
        """Display an error message."""
        self.console.print(f"  [error]✗ Error:[/error] {message}")
        self.console.print()

    def show_goodbye(self, stats: dict):
        """Display goodbye message with final stats."""
        self.console.print()
        self.show_stats(stats)
        self.console.print("[dim]  Goodbye! Session ended.[/dim]")
        self.console.print()
