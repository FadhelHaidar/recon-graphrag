"""Memgraph vector, text, and uniqueness index setup."""

from __future__ import annotations

from typing import NoReturn

from recon_graphrag.graphdb._community_publication import verify_memgraph_community_generation_constraint
from recon_graphrag.graphdb.cypher import escape_cypher_identifier
from recon_graphrag.graphdb.index_manager import _BaseIndexManager


class IndexManager(_BaseIndexManager):
    """Manage Memgraph native vector, text, and uniqueness indexes."""

    _ignore_existing_constraint = True

    def create_indexes(self) -> None:
        """Create required Memgraph indexes, reusing compatible existing definitions."""
        existing = self._inspect_indexes()
        vector_indexes = self._inspect_vector_indexes()
        self._ensure_vector_index(
            existing, name=self.config.entity_vector_index, label=self.config.entity_label,
            embedding_property="embedding", vector_indexes=vector_indexes,
        )
        self._ensure_text_index(
            existing, name=self.config.entity_fulltext_index, label=self.config.entity_label, properties=["name"],
        )
        self._ensure_vector_index(
            existing, name=self.config.community_vector_index, label=self.config.community_label,
            embedding_property=self.config.community_report_embedding_property, vector_indexes=vector_indexes,
        )
        self._create_constraints()
        self._create_property_indexes()

    def _inspect_indexes(self) -> list[dict]:
        try:
            return self.graph_store.execute_query("SHOW INDEX INFO")
        except Exception:
            raise RuntimeError("Cannot verify existing Memgraph indexes. Grant index-inspection access and retry; no indexes changed.") from None

    def _inspect_vector_indexes(self) -> list[dict] | None:
        try:
            return self.graph_store.execute_query("SHOW VECTOR INDEX INFO")
        except Exception:
            return None

    @staticmethod
    def _index_signature(row: dict) -> tuple[str | None, str, str | None, list[str]]:
        raw_kind = str(row.get("index type") or "")
        lowered = raw_kind.lower()
        name = row.get("index name") or row.get("name")
        if lowered.startswith("label_text"):
            kind = "text"
            if "name:" in raw_kind:
                name = raw_kind.split("name:", 1)[1].split(")", 1)[0].strip()
        elif "vector" in lowered:
            kind = "vector"
        elif lowered.startswith("label+property"):
            kind = "range"
        else:
            kind = lowered
        label = row.get("label")
        if isinstance(label, str):
            label = label.rsplit(":", 1)[-1] or None
        raw_props = row.get("property")
        props = [raw_props] if isinstance(raw_props, str) else ([] if raw_props is None else list(raw_props))
        return name, kind, label, props

    def _ensure_vector_index(
        self, existing: list[dict], *, name: str, label: str, embedding_property: str,
        vector_indexes: list[dict] | None = None,
    ) -> None:
        for row in existing:
            row_name, kind, row_label, props = self._index_signature(row)
            if kind != "vector":
                continue
            schema_matches = row_label == label and props == [embedding_property]
            info = self._match_vector_info(vector_indexes, name=row_name, label=row_label or "", embedding_property=props[0] if props else "")
            resolved_name = row_name or (info or {}).get("index_name")
            if resolved_name is None:
                if schema_matches:
                    self._reject_unverifiable(name)
                continue
            if resolved_name != name:
                if schema_matches:
                    self._raise_if_incompatible(name, [f"schema is indexed under another name {resolved_name!r}"])
                continue
            self._raise_if_incompatible(
                name,
                self._definition_problems(kind, row_label, props, expected_kind="vector", expected_label=label, expected_properties=[embedding_property]),
            )
            if info is None:
                self._reject_unverifiable(name)
            self._raise_if_incompatible(name, self._vector_config_problems(info))
            return
        self.graph_store.create_vector_index(name=name, label=label, embedding_property=embedding_property, dimensions=self.embedding_dim)

    @staticmethod
    def _match_vector_info(vector_indexes: list[dict] | None, *, name: str | None, label: str, embedding_property: str) -> dict | None:
        for row in vector_indexes or []:
            if name is not None:
                if row.get("index_name") == name:
                    return row
                continue
            if str(row.get("label") or "").rsplit(":", 1)[-1] == label and row.get("property") == embedding_property:
                return row
        return None

    def _vector_config_problems(self, info: dict) -> list[str]:
        problems: list[str] = []
        if (dimension := info.get("dimension")) != self.embedding_dim:
            problems.append(f"dimensions={dimension}, expected {self.embedding_dim}")
        if str(metric := info.get("metric")).lower() != "cos":
            problems.append(f"similarity={metric!r}, expected 'cos'")
        return problems

    def _ensure_text_index(self, existing: list[dict], *, name: str, label: str, properties: list[str]) -> None:
        for row in existing:
            row_name, kind, row_label, row_props = self._index_signature(row)
            if row_name == name:
                self._raise_if_incompatible(
                    name,
                    self._definition_problems(kind, row_label, row_props, expected_kind="text", expected_label=label, expected_properties=properties),
                )
                return
            if kind == "text" and row_label == label and row_props == properties:
                if row_name is None:
                    return
                self._raise_if_incompatible(name, [f"schema is indexed under another name {row_name!r}"])
        self.graph_store.create_fulltext_index(name=name, label=label, node_properties=properties)

    @staticmethod
    def _reject_unverifiable(name: str) -> NoReturn:
        raise ValueError(
            f"Cannot verify dimensions and similarity for Memgraph index {name!r}: SHOW INDEX INFO omits its vector configuration. "
            "Call store.drop_indexes() and re-run index setup; existing indexes are never dropped automatically."
        )

    def _drop_index_statements(self, name: str) -> tuple[str, ...]:
        ident = escape_cypher_identifier(name)
        return (f"DROP VECTOR INDEX {ident}", f"DROP TEXT INDEX {ident}")

    def _create_community_constraint(self) -> None:
        try:
            self.graph_store.execute_query("CREATE CONSTRAINT ON (c:Community) ASSERT c.uid IS UNIQUE")
        except Exception as e:
            if "already exists" in str(e).lower():
                return
            raise RuntimeError(f"Failed to create the Community uniqueness constraint: {e}") from e

    def _create_community_generation_constraint(self) -> None:
        try:
            self.graph_store.execute_query("CREATE CONSTRAINT ON (g:CommunityGeneration) ASSERT g.graph_name IS UNIQUE")
        except Exception as e:
            if "already exists" not in str(e).lower():
                raise RuntimeError(f"Failed to create the CommunityGeneration uniqueness constraint: {e}") from e
        verify_memgraph_community_generation_constraint(self.graph_store)

    def _uid_constraint_cypher(self, label: str) -> str:
        return f"CREATE CONSTRAINT ON (n:{label}) ASSERT n.uid IS UNIQUE"

    def _create_property_indexes(self) -> None:
        for statement in (
            "CREATE INDEX ON :Chunk(id)",
            "CREATE INDEX ON :Chunk(graph_name)",
            "CREATE INDEX ON :__Entity__(id)",
            "CREATE INDEX ON :__Entity__(canonical_key)",
            "CREATE INDEX ON :__Entity__(human_readable_id)",
            "CREATE INDEX ON :__Entity__(graph_name)",
            "CREATE INDEX ON :Claim(id)",
            "CREATE INDEX ON :Community(graph_name)",
            "CREATE INDEX ON :Community(level)",
        ):
            try:
                self.graph_store.execute_query(statement)
            except Exception as exc:
                if "already exists" not in str(exc).lower():
                    raise

    def verify(self) -> None:
        """Print current Memgraph indexes, node counts, and relationship counts."""
        print("\n=== Indexes ===")
        try:
            for idx in self.graph_store.execute_query("SHOW INDEX INFO"):
                print(f"  {idx}")
        except Exception as exc:
            print(f"  Could not list indexes: {exc}")
        self._print_graph_counts()
