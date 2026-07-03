"""查所有要扩的包的具体模块列表"""
import importlib, os, site

pkgs_to_check = {
    "langgraph": None,
    "langchain": None,
    "langchain_core": None,
    "langchain_community": ["tools", "agent_toolkits", "chat_models", "embeddings"],
}

for pkg_name, wanted_modules in pkgs_to_check.items():
    try:
        mod = importlib.import_module(pkg_name)
        if mod.__file__ is None:
            for sp in site.getsitepackages():
                candidate = os.path.join(sp, pkg_name)
                if os.path.isdir(candidate):
                    path = candidate
                    break
            else:
                print(f"\n{pkg_name}: SKIP (namespace, no path)")
                continue
        else:
            path = os.path.dirname(mod.__file__)

        submods = []
        top_files = []
        for item in sorted(os.listdir(path)):
            full = os.path.join(path, item)
            if item.endswith(".py") and not item.startswith("_") and item != "test":
                top_files.append(item[:-3])
            elif os.path.isdir(full) and not item.startswith("_") and item != "tests":
                if os.path.exists(os.path.join(full, "__init__.py")):
                    submods.append(item)

        if wanted_modules is None:
            target = submods + top_files
        else:
            target = [m for m in (submods + top_files) if m in wanted_modules]

        print(f"\n{pkg_name}:")
        print(f"  submodules ({len(submods)}): {submods}")
        print(f"  top-level files ({len(top_files)}): {top_files}")
        print(f"  will index ({len(target)}): {target}")
    except Exception as e:
        print(f"\n{pkg_name}: ERROR - {e}")
