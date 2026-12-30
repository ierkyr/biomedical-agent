import importlib
import pkgutil
from pathlib import Path

from tools.tool import Tool


class ToolRegistry:

    def __init__(self):
        self.tools = {}

    def register(self, tool: Tool):
        self.tools[tool.name] = tool

    def get(self, name: str):
        return self.tools.get(name)

    def list_tools(self):
        return list(self.tools.values())

    def discover(self):
        """Register every tool exported by a module in the tools package.

        A tool module exposes a module-level list named TOOLS. Dropping a new
        module with TOOLS into src/tools/ is all that is needed to add tools.
        """
        package_dir = Path(__file__).parent

        for module_info in pkgutil.iter_modules([str(package_dir)]):
            module = importlib.import_module(f"tools.{module_info.name}")

            for tool in getattr(module, "TOOLS", []):
                self.register(tool)
