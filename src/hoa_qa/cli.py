from __future__ import annotations

import typer

app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.command("whatsapp")
def whatsapp() -> None:
    """Run the WhatsApp webhook bot (Evolution API)."""
    from hoa_qa.whatsapp_app import run_whatsapp

    run_whatsapp()


def main() -> None:
    app()


def whatsapp_app() -> None:
    whatsapp()


if __name__ == "__main__":
    main()
