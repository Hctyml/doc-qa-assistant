"""
Python 源码索引器：从安装的包中提取 public API 的 docstring 和函数签名。

langchain v1 文档侧重概念和教程，API 参考页不够详细。这个 loader 直接
从源码中提取 class/function 的 docstring，补上 API 参考缺口。

用法：
    loader = SourceLoader()
    docs = loader.load()  # → list[Document]
"""

import ast
import os
import sys
from pathlib import Path
from typing import Optional

from .loader import Document


# ── 要索引的包和模块清单 ──

# 每个条目: (包名, 安装路径, 要索引的子模块列表, None=全部)
PACKAGE_SPECS = [
    # ── langchain_openai：OpenAI 集成（ChatOpenAI 等 API 参考）──
    (
        "langchain_openai",
        None,
        None,  # 全部模块
    ),
    # ── langgraph：Graph/Agent/Workflow 框架（explanation 象限关键）──
    (
        "langgraph",
        None,
        None,  # 全部 17 个模块
    ),
]


def _get_package_path(package_name: str) -> Optional[str]:
    """获取已安装包的路径"""
    try:
        # 先看 sys.modules 里有没有
        if package_name in sys.modules:
            mod = sys.modules[package_name]
            path = _get_mod_path(mod)
            if path:
                return path
        # 动态导入
        mod = __import__(package_name)
        return _get_mod_path(mod)
    except Exception:
        pass
    return None


def _get_mod_path(mod) -> Optional[str]:
    """获取模块的目录路径（兼容 namespace package）"""
    if mod.__file__:
        return os.path.dirname(mod.__file__)
    # namespace package (PEP 420): __file__ 为 None，用 __path__
    if hasattr(mod, "__path__") and mod.__path__:
        return mod.__path__[0]
    return None


def _is_public_module(name: str) -> bool:
    """判断是否为公开模块（排除私有 + 测试）"""
    return not name.startswith("_") and name != "test" and name != "tests"


def _extract_class_info(node: ast.ClassDef) -> dict:
    """从 AST ClassDef 提取类信息"""
    # 类 docstring
    docstring = ast.get_docstring(node)

    # 提取基类名
    bases = []
    for base in node.bases:
        if isinstance(base, ast.Name):
            bases.append(base.id)
        elif isinstance(base, ast.Attribute):
            bases.append(ast.unparse(base))

    # 提取 __init__ 方法签名
    init_sig = None
    init_doc = None
    for item in node.body:
        if isinstance(item, ast.FunctionDef) and item.name == "__init__":
            init_sig = _function_signature(item)
            init_doc = ast.get_docstring(item)
            break

    return {
        "name": node.name,
        "bases": bases,
        "docstring": docstring,
        "init_signature": init_sig,
        "init_doc": init_doc,
    }


def _function_signature(node: ast.FunctionDef) -> str:
    """从 AST FunctionDef 提取函数签名"""
    # 组装参数列表
    args = []
    # 处理所有参数类型
    all_args = node.args
    params = []
    # positional args
    for arg in all_args.args:
        annotation = ast.unparse(arg.annotation) if arg.annotation else ""
        if annotation:
            params.append(f"{arg.arg}: {annotation}")
        else:
            params.append(arg.arg)
    # vararg (*args)
    if all_args.vararg:
        annotation = ast.unparse(all_args.vararg.annotation) if all_args.vararg.annotation else ""
        if annotation:
            params.append(f"*{all_args.vararg.arg}: {annotation}")
        else:
            params.append(f"*{all_args.vararg.arg}")
    # keyword-only args
    for arg, default in zip(all_args.kwonlyargs, all_args.kw_defaults or []):
        annotation = ast.unparse(arg.annotation) if arg.annotation else ""
        default_str = ast.unparse(default) if default is not None else None
        if annotation and default_str:
            params.append(f"{arg.arg}: {annotation} = {default_str}")
        elif annotation:
            params.append(f"{arg.arg}: {annotation}")
        elif default_str:
            params.append(f"{arg.arg}={default_str}")
        else:
            params.append(arg.arg)
    # kwarg (**kwargs)
    if all_args.kwarg:
        annotation = ast.unparse(all_args.kwarg.annotation) if all_args.kwarg.annotation else ""
        if annotation:
            params.append(f"**{all_args.kwarg.arg}: {annotation}")
        else:
            params.append(f"**{all_args.kwarg.arg}")

    # 返回值
    returns = ""
    if node.returns:
        returns = f" -> {ast.unparse(node.returns)}"

    return f"def {node.name}({', '.join(params)}){returns}"


def _parse_source_file(filepath: str) -> list[dict]:
    """解析单个 Python 源文件，提取所有公开 API 元素

    Returns:
        [{"type": "class"|"function"|"module", "name": ..., "content": ...}, ...]
    """
    try:
        with open(filepath, encoding="utf-8") as f:
            source = f.read()
    except Exception:
        return []

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    results = []

    # 模块 docstring
    module_doc = ast.get_docstring(tree)
    if module_doc:
        results.append({
            "type": "module",
            "name": os.path.basename(filepath),
            "content": module_doc,
        })

    for node in ast.iter_child_nodes(tree):
        # ── 公开类 ──
        if isinstance(node, ast.ClassDef) and _is_public_module(node.name):
            info = _extract_class_info(node)
            if not info["docstring"] and not info["init_doc"]:
                continue  # 没 docstring 的类跳过（内部实现细节）

            content = f"class {info['name']}"
            if info["bases"]:
                content += f"({', '.join(info['bases'])})"

            if info["docstring"]:
                content += f"\n{info['docstring']}"

            if info["init_signature"]:
                content += f"\n\n{info['init_signature']}"
                if info["init_doc"]:
                    content += f"\n{info['init_doc']}"

            results.append({
                "type": "class",
                "name": info["name"],
                "content": content,
            })

        # ── 公开函数（非类内，非私有）──
        if isinstance(node, ast.FunctionDef) and _is_public_module(node.name):
            docstring = ast.get_docstring(node)
            if not docstring:
                continue

            sig = _function_signature(node)
            content = f"{sig}\n{docstring}"

            results.append({
                "type": "function",
                "name": node.name,
                "content": content,
            })

    return results


class SourceLoader:
    """Python 源码 API 文档加载器"""

    def __init__(self, packages: list = None):
        """
        Args:
            packages: 自定义包清单，默认用 PACKAGE_SPECS
        """
        self.packages = packages or PACKAGE_SPECS

    def load(self) -> list[Document]:
        """加载所有配置包的源码文档

        Returns:
            Document 列表，source="langchain-source"
        """
        all_docs = []

        for pkg_name, pkg_path, modules in self.packages:
            # 获取安装路径
            if pkg_path is None:
                pkg_path = _get_package_path(pkg_name)

            if pkg_path is None:
                print(f"  [WARN] Package not found: {pkg_name}")
                continue

            py_file_count = 0

            for item in sorted(os.listdir(pkg_path)):
                full_path = os.path.join(pkg_path, item)

                if item.endswith(".py") and _is_public_module(item[:-3]):
                    # 顶层 .py 文件
                    if modules is not None and item[:-3] not in modules:
                        continue
                    results = _parse_source_file(full_path)
                    py_file_count += 1

                elif os.path.isdir(full_path):
                    # 子包
                    if not os.path.exists(os.path.join(full_path, "__init__.py")):
                        continue
                    if not _is_public_module(item):
                        continue
                    if modules is not None and item not in modules:
                        continue

                    for py_file in sorted(os.listdir(full_path)):
                        if not py_file.endswith(".py"):
                            continue
                        if not _is_public_module(py_file[:-3]):
                            continue

                        fpath = os.path.join(full_path, py_file)
                        file_results = _parse_source_file(fpath)
                        py_file_count += 1

                        for r in file_results:
                            module_path = f"{pkg_name}/{item}/{py_file[:-3]}"
                            all_docs.append(Document(
                                content=r["content"],
                                source="langchain-source",
                                heading_path=f"{pkg_name} > {item} > {r['name']}",
                                url=f"file://{fpath}",
                            ))

                    continue  # 目录已处理完毕

                else:
                    continue

                # 顶层 .py 文件的结果
                fpath = full_path
                for r in results:
                    all_docs.append(Document(
                        content=r["content"],
                        source="langchain-source",
                        heading_path=f"{pkg_name} > {r['name']}",
                        url=f"file://{fpath}",
                    ))

            print(f"  [OK] {pkg_name}: {py_file_count} source files, {len(all_docs)} API docs")

        return all_docs
