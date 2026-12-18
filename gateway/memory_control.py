"""The memory part of the MCP control plane: the tools a person holds over memories.

A person manages memories in the console or through the REST API (#906: anything a person can do there, an
agent in an MCP client can do through MCP). This module is the memory part of that server (#918), and it is
nothing else: the tools' names, what each tells the model, and how an answer is shaped for it. It does not
know where memories are kept, how they are reached, or who is calling. Every call goes through a `Seam`, an
object that answers as the caller's API key does on the REST route of the same work; a gateway that serves
this module binds it to its memory plane, and a test binds it to a stand-in. The tools can do no more than
the routes they stand on: what the key may not reach is refused by the seam, in the chapter's own codes.

This module is the memory control plane: the reads, and the writes that make, change and remove a memory.
The writes that touch records and grants follow, and the tools are registered on the shared `/v1/mcp`
endpoint once that interface is in (xianshujun's #906 draft).
"""
from __future__ import annotations

import json
from typing import Protocol


class Refused(Exception):
    """A seam's refusal, in the Memories chapter's terms: `code` is its error code
    (memory_not_found, memory_forbidden, memory_invalid, memory_unsupported, …)."""

    def __init__(self, code: str, message: str = ""):
        super().__init__(message or code)
        self.code, self.message = code, message


class BadArgument(Exception):
    """An argument that does not make a call: said in the module's own words, never the seam's."""

    def __init__(self, key: str, wanted: str):
        super().__init__(f"`{key}` {wanted}")
        self.key, self.wanted = key, wanted


class Seam(Protocol):
    """Memories as the caller's API key reaches them, one method per REST route this module stands on.
    Each answer is the route's own: the objects of the Memories chapter, already presented to this caller."""

    async def memories(self, query: dict) -> dict:
        """`GET /v1/memories`: {"object": "list", "data": [...]}, under the filters given (parent, ancestor,
        granted, q, sort, counts)."""
    async def memory(self, mid: str) -> dict:
        """`GET /v1/memories/{mid}`: the memory, with its `used_by`."""
    async def providers(self) -> dict:
        """`GET /v1/memories/providers`: what each engine can do here, and whether it is connected."""
    async def types(self) -> dict:
        """`GET /v1/memories/types`: the record types, the core ones and each engine's."""
    async def schema(self, mid: str) -> dict:
        """`GET /v1/memories/{mid}/schema`: the memory's types and relations, and what its engine applies."""
    async def grants(self, mid: str) -> dict:
        """`GET /v1/memories/{mid}/grants`: who holds what on the memory."""
    async def harness_memories(self, hid: str) -> dict:
        """`GET /v1/harnesses/{hid}/memories`: what a harness's agent may reach, and its two settings."""
    async def create(self, body: dict) -> dict:
        """`POST /v1/memories`: the memory made, as the route answers it."""
    async def update(self, mid: str, patch: dict) -> dict:
        """`PUT /v1/memories/{mid}`: the memory after the change, as the route answers it."""
    async def delete(self, mid: str) -> dict:
        """`DELETE /v1/memories/{mid}`: the id, and every memory that went with it."""


TEXT_CAP = 30_000          # the most text one tool result carries back to the model

_MID = {"type": "string", "description": "A memory id, as memory_list answers it."}
_HID = {"type": "string", "description": "A harness id, as the console shows it."}
_READ = {"readOnlyHint": True, "destructiveHint": False}
# What a tool does in the MCP annotations' terms, where it is not a read: a write changes the memory
# it names, and a delete takes it and everything below it away.
_HINTS = {
    "memory_create": {"readOnlyHint": False, "destructiveHint": False},
    "memory_update": {"readOnlyHint": False, "destructiveHint": False},
    "memory_delete": {"readOnlyHint": False, "destructiveHint": True},
}

_TOOLS = [
    {"name": "memory_list",
     "description": ("List the memories this key can reach: the top-level ones, or the children of `parent`, or "
                     "everything below `ancestor`, or (granted) only those shared with it. Each says its engine, "
                     "when it was last used and by whom. `counts` false is faster when only names are wanted."),
     "inputSchema": {"type": "object", "additionalProperties": False, "properties": {
         "parent": {"type": "string", "description": "List the children of this memory instead of the top level."},
         "ancestor": {"type": "string", "description": "List the whole subtree below this memory."},
         "granted": {"type": "boolean", "description": "Only the memories shared with this key or its teams."},
         "q": {"type": "string", "description": "Keep the memories whose name or description has this text."},
         "sort": {"type": "string", "enum": ["name", "recent"], "description": "recent: the one used last first."},
         "counts": {"type": "boolean", "description": "Whether to count each memory's records (default true)."}}}},
    {"name": "memory_get",
     "description": "One memory, by id: its name, description, engine, where it sits in the tree, and who uses it.",
     "inputSchema": {"type": "object", "additionalProperties": False, "required": ["id"],
                     "properties": {"id": _MID}}},
    {"name": "memory_providers",
     "description": ("The engines a memory can be kept by here: what each one can do (schema, graph, files…) "
                     "and whether it is connected in this workspace."),
     "inputSchema": {"type": "object", "additionalProperties": False, "properties": {}}},
    {"name": "memory_types",
     "description": "The record types a memory can hold: the core ones, and each engine's own.",
     "inputSchema": {"type": "object", "additionalProperties": False, "properties": {}}},
    {"name": "memory_schema_get",
     "description": ("A memory's schema: the types it holds and the relations between them, and what its engine "
                     "does with a schema at all."),
     "inputSchema": {"type": "object", "additionalProperties": False, "required": ["id"],
                     "properties": {"id": _MID}}},
    {"name": "memory_grants_list",
     "description": "Who holds what on a memory: the principals and their privileges (read, write, …).",
     "inputSchema": {"type": "object", "additionalProperties": False, "required": ["id"],
                     "properties": {"id": _MID}}},
    {"name": "harness_memories_list",
     "description": ("What a harness's agent may reach in memory, and its settings: where it writes by default, "
                     "and whether each finished task is kept."),
     "inputSchema": {"type": "object", "additionalProperties": False, "required": ["harness"],
                     "properties": {"harness": _HID}}},
    {"name": "memory_create",
     "description": ("Make a memory: a place for records, at the top level or under `parent_id`. `provider` picks "
                     "the engine; without it a child inherits its parent's and a top-level one gets the default."),
     "inputSchema": {"type": "object", "additionalProperties": False, "required": ["name"], "properties": {
         "name": {"type": "string", "description": "What the memory is called."},
         "description": {"type": "string", "description": "What it is for, in one line."},
         "parent_id": {"type": "string", "description": "Make it a child of this memory."},
         "provider": {"type": "string", "description": "The engine to keep it in, as memory_providers lists them."},
         "restricted": {"type": "boolean",
                        "description": "Only the principals it is granted to may reach it (default false)."}}}},
    {"name": "memory_update",
     "description": ("Change a memory: its name or description, where it sits in the tree (`parent_id`), or "
                     "whether it is restricted. Moving or restricting it needs `delete` on it."),
     "inputSchema": {"type": "object", "additionalProperties": False, "required": ["id"], "properties": {
         "id": _MID,
         "name": {"type": "string", "description": "The new name."},
         "description": {"type": "string", "description": "The new description."},
         "parent_id": {"type": "string", "description": "The memory to move it under."},
         "restricted": {"type": "boolean", "description": "Whether only granted principals reach it."}}}},
    {"name": "memory_delete",
     "description": ("Delete a memory and every memory below it, here and at its engine. The answer lists "
                     "what went. This cannot be undone."),
     "inputSchema": {"type": "object", "additionalProperties": False, "required": ["id"],
                     "properties": {"id": _MID}}},
]


def tools() -> list[dict]:
    """The MCP tools this module lists, each annotated with what it does: reading or changing."""
    return [{"name": t["name"], "description": t["description"], "inputSchema": t["inputSchema"],
             "annotations": dict(_HINTS.get(t["name"], _READ))} for t in _TOOLS]


def _text(obj) -> str:
    s = json.dumps(obj, ensure_ascii=False, indent=1)
    return s if len(s) <= TEXT_CAP else s[:TEXT_CAP] + "\n… (cut: narrow the listing)"


def _id(args: dict, key: str) -> str:
    v = args.get(key)
    if not isinstance(v, str) or not v.strip():
        raise BadArgument(key, "is a non-empty string.")
    return v.strip()


def _flag(args: dict, key: str) -> bool | None:
    v = args.get(key)
    if v is None:
        return None
    if not isinstance(v, bool):
        raise BadArgument(key, "is true or false.")
    return v


async def run(seam: Seam, name: str, arguments) -> tuple[str, bool]:
    """One call of a control-plane memory tool: (the text the model reads, whether it is an error)."""
    if arguments is None:
        arguments = {}
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments or "{}")
        except ValueError:
            return "the arguments are not JSON", True
    if not isinstance(arguments, dict):
        return "the arguments are not a JSON object", True
    args = arguments
    try:
        if name == "memory_list":
            query = {}
            for k in ("parent", "ancestor", "q"):
                if args.get(k) is not None:
                    query[k] = _id(args, k)
            if args.get("sort") is not None:
                query["sort"] = args["sort"]
            for k in ("granted", "counts"):
                flag = _flag(args, k)
                if flag is not None:
                    query[k] = flag
            if query.get("sort") not in (None, "name", "recent"):
                return "`sort` is name or recent.", True
            return _text(await seam.memories(query)), False
        if name == "memory_get":
            return _text(await seam.memory(_id(args, "id"))), False
        if name == "memory_providers":
            return _text(await seam.providers()), False
        if name == "memory_types":
            return _text(await seam.types()), False
        if name == "memory_schema_get":
            return _text(await seam.schema(_id(args, "id"))), False
        if name == "memory_grants_list":
            return _text(await seam.grants(_id(args, "id"))), False
        if name == "harness_memories_list":
            return _text(await seam.harness_memories(_id(args, "harness"))), False
        if name == "memory_create":
            body = {"name": _id(args, "name")}
            for k in ("description", "parent_id", "provider"):
                if args.get(k) is not None:
                    body[k] = _id(args, k)
            flag = _flag(args, "restricted")
            if flag is not None:
                body["restricted"] = flag
            return _text(await seam.create(body)), False
        if name == "memory_update":
            mid = _id(args, "id")
            patch = {}
            for k in ("name", "description", "parent_id"):
                if args.get(k) is not None:
                    patch[k] = _id(args, k)
            flag = _flag(args, "restricted")
            if flag is not None:
                patch["restricted"] = flag
            if not patch:
                raise BadArgument("id", "alone changes nothing: give name, description, parent_id or restricted.")
            return _text(await seam.update(mid, patch)), False
        if name == "memory_delete":
            return _text(await seam.delete(_id(args, "id"))), False
        return f"No tool named {name!r} on this server.", True
    except Refused as e:
        # not found and not permitted read the same to a caller, as they do on the agent's tools
        if e.code in ("memory_not_found", "memory_forbidden"):
            return "There is no such memory within your reach.", True
        return e.message or "The memory service refused the call.", True
    except BadArgument as e:
        return f"The arguments do not make a call: {e}", True
    except Exception:
        # a seam's own failure: one neutral line, and none of its words reach the caller
        return "The memory service could not answer the call.", True
