import typer
import sys
from rich.console import Console
from rich.table import Table
from audiff.core.diff import AudioDiff

app = typer.Typer()
console = Console()

@app.command()
def compare(
    file1: str = typer.Argument(..., help="Path to reference audio file"),
    file2: str = typer.Argument(..., help="Path to target audio file"),
    sr: int = typer.Option(22050, help="Sampling rate to process at"),
    verbose: bool = typer.Option(False, help="Show all segments including matches")
):
    """
    Compare two audio files and report differences.
    """
    console.print(f"[bold blue]Audiff[/bold blue]: Comparing [green]{file1}[/green] vs [green]{file2}[/green]")
    
    try:
        diff = AudioDiff(file1, file2, sr=sr)
        with console.status("[bold green]Computing differences...[/bold green]"):
            diff.compute()
        
        segments = diff.report()
        
        table = Table(title="Comparison Results")
        table.add_column("Start (s)", justify="right", style="cyan", no_wrap=True)
        table.add_column("End (s)", justify="right", style="cyan")
        table.add_column("Type", style="magenta")
        table.add_column("Details", style="white")
        
        match_count = 0
        diff_count = 0
        
        for seg in segments:
            if seg.type == 'MATCH':
                match_count += 1
                if verbose:
                    table.add_row(f"{seg.start_time:.2f}", f"{seg.end_time:.2f}", seg.type, "")
            else:
                diff_count += 1
                details_str = ", ".join([f"{k}: {v:.2f}" if isinstance(v, float) else f"{k}: {v}" for k, v in seg.details.items()])
                table.add_row(f"{seg.start_time:.2f}", f"{seg.end_time:.2f}", f"[bold red]{seg.type}[/bold red]", details_str)
        
        console.print(table)
        console.print(f"\nSummary: {match_count} matching segments, {diff_count} differences found.")
        
    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    app()
