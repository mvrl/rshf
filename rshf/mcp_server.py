"""Read-only Model Context Protocol interface to rshf."""

from importlib.resources import files

from . import hub, registry


def get_model_guide(architecture: str) -> str:
    """Read the bundled usage guide for a name from list_architectures (offline)."""
    module = registry._model_target(architecture.strip()).split('.')[0]
    return files('rshf').joinpath(module, 'README.md').read_text(encoding='utf-8')


def list_pretrained(query: str = '') -> list[str]:
    """Search checkpoint IDs by case-insensitive substring via Hugging Face, without loading weights."""
    try:
        return hub.list_pretrained(query.strip())
    except Exception:
        # Keep transport errors and request details out of client responses.
        raise RuntimeError('Could not fetch checkpoints from Hugging Face. Try again later.') from None


def create_server():
    from mcp.server.fastmcp import FastMCP

    server = FastMCP('rshf')
    server.tool()(registry.list_architectures)
    server.tool()(get_model_guide)
    server.tool()(list_pretrained)
    return server


def main():
    try:
        server = create_server()
    except ModuleNotFoundError as exc:
        if exc.name == 'mcp':
            raise SystemExit('Install rshf[mcp] to run rshf-mcp.') from None
        raise
    server.run(transport='stdio')


if __name__ == '__main__':
    main()
