"""Tests for GraphBuilderPipeline structured-data ingestion."""

import hashlib
import sqlite3
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from recon_graphrag.extraction.schema import (
    GraphSchema,
    NodeType,
    RelationshipType,
)
from recon_graphrag.extraction.structured import (
    ColumnEntity,
    RowMapping,
    RowRelationship,
    TextColumn,
)
from recon_graphrag.pipelines.graphrag_pipeline import GraphBuilderPipeline
from tests.pipelines.test_graph_builder import FakeGraphStore, RealWriterFakeGraphStore


def _hashed_doc_id(source):
    return "doc:" + hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]


def _file_doc_id(path, sheet=None):
    identity = str(Path(path).resolve())
    if sheet is not None:
        identity += f"\x00{sheet}"
    return _hashed_doc_id(identity)


def _write_orders(
    path,
    order_id="O-1",
    supplier_name="Acme Corp",
    product_name="Widget",
    price="9.99",
):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "order_id,supplier_name,product_name,price\n"
        f"{order_id},{supplier_name},{product_name},{price}\n",
        encoding="utf-8",
    )


ROWS = [
    {
        "order_id": "O-1",
        "supplier_name": "Acme Corp",
        "product_name": "Widget",
        "price": "9.99",
        "notes": "Widget uses the AX-9 chip made by ChipCo.",
    },
    {
        "order_id": "O-2",
        "supplier_name": "Acme Corp",
        "product_name": "Widget",
        "price": "9.99",
        "notes": "",
    },
]


@pytest.fixture
def mapping():
    return RowMapping(
        entities=[
            ColumnEntity(label="Company", identity_column="supplier_name"),
            ColumnEntity(
                label="Product",
                identity_column="product_name",
                properties={"price": "unit_price"},
                types={"unit_price": "FLOAT"},
            ),
        ],
        relationships=[RowRelationship("Company", "SUPPLIES", "Product")],
        record_id_column="order_id",
    )


@pytest.fixture
def fake_writer():
    writer = MagicMock()
    writer.write_graph_document = MagicMock(
        return_value={"documents": 1, "chunks": 2, "entities": 2, "relationships": 1}
    )
    return writer


def _make_pipeline(llm, fake_writer):
    return GraphBuilderPipeline(
        graph_store=FakeGraphStore(),
        llm=llm,
        embedder=MagicMock(),
        graph_writer=fake_writer,
        perform_entity_resolution=False,
        embed_entities=False,
        summarize_descriptions=False,
    )


@pytest.mark.asyncio
async def test_direct_only_makes_zero_llm_calls(mapping, fake_writer):
    llm = MagicMock()
    llm.ainvoke = AsyncMock()
    pipeline = _make_pipeline(llm, fake_writer)

    result = await pipeline.build_from_rows(
        [dict(row, notes="") for row in ROWS],
        mapping,
        metadata={"source": "orders"},
    )

    llm.ainvoke.assert_not_called()
    assert result["extraction"]["chunks"] == 2
    assert result["extraction"]["llm_rows"] == 0
    assert "validation" in result

    doc = fake_writer.write_graph_document.call_args.args[0]
    assert doc.document.id == _hashed_doc_id("orders")
    assert [chunk.metadata["record_id"] for chunk in doc.chunks] == ["O-1", "O-2"]

    entities = {e.canonical_key: e for e in doc.entities}
    assert set(entities) == {"Company:Acme Corp", "Product:Widget"}
    product = entities["Product:Widget"]
    assert product.type == "Product"
    assert product.properties["name"] == "Widget"
    assert product.properties["unit_price"] == 9.99
    assert product.properties["description"]  # deterministic, non-empty

    # Same relationship across both rows dedups to one record with a bumped count.
    (rel,) = doc.relationships
    assert rel.type == "SUPPLIES"
    assert rel.observation_count == 2


@pytest.mark.asyncio
async def test_repeated_rows_retain_complementary_entity_properties(fake_writer):
    mapping = RowMapping(
        entities=[ColumnEntity(
            label="Person",
            identity_column="name",
            properties={"email": "email", "phone": "phone"},
        )],
    )
    pipeline = _make_pipeline(MagicMock(), fake_writer)

    await pipeline.build_from_rows(
        [
            {"name": "Alice", "email": "alice@example.com"},
            {"name": "Alice", "phone": "555-0100"},
        ],
        mapping,
        metadata={"source": "contacts"},
        finalize=False,
    )

    doc = fake_writer.write_graph_document.call_args.args[0]
    (entity,) = doc.entities
    assert entity.canonical_key == "Person:Alice"
    assert entity.properties["email"] == "alice@example.com"
    assert entity.properties["phone"] == "555-0100"
    assert "alice@example.com" in entity.properties["description"]
    assert "555-0100" in entity.properties["description"]
    assert len(entity.description_observations) == 2
    assert len(doc.evidence_links) == 2


@pytest.mark.asyncio
async def test_cross_label_same_name_stays_separate(fake_writer):
    mapping = RowMapping(
        entities=[
            ColumnEntity(label="Company", identity_column="brand"),
            ColumnEntity(label="Product", identity_column="item"),
        ],
    )
    pipeline = _make_pipeline(MagicMock(), fake_writer)

    await pipeline.build_from_rows(
        [{"brand": "Mercury", "item": "Mercury"}],
        mapping,
        metadata={"source": "collide"},
        finalize=False,
    )

    doc = fake_writer.write_graph_document.call_args.args[0]
    assert len(doc.entities) == 2
    assert len({e.id for e in doc.entities}) == 2  # distinct uuids


@pytest.mark.asyncio
async def test_text_columns_merge_llm_extraction_and_anchor(mapping, fake_writer):
    mapping = RowMapping(
        entities=mapping.entities,
        relationships=mapping.relationships,
        text_columns=[TextColumn("notes", anchor_label="Product")],
        record_id_column=mapping.record_id_column,
    )
    llm = MagicMock()
    llm.ainvoke = AsyncMock(return_value=MagicMock(content='''
    {
        "nodes": [
            {"id": "Widget", "label": "Product", "properties": {"name": "Widget"}},
            {"id": "ChipCo", "label": "Company", "properties": {"name": "ChipCo"}}
        ],
        "relationships": []
    }
    '''))
    pipeline = _make_pipeline(llm, fake_writer)

    result = await pipeline.build_from_rows(
        ROWS,
        mapping,
        metadata={"source": "orders"},
        max_gleanings=0,
        finalize=False,
    )

    # Only the row with non-empty notes gets an LLM pass.
    assert llm.ainvoke.await_count == 1
    assert result["extraction"]["llm_rows"] == 1

    doc = fake_writer.write_graph_document.call_args.args[0]
    entities = {e.canonical_key for e in doc.entities}
    # Direct scoped keys plus LLM name-keyed entities. F7: the LLM's local IDs
    # are document-scoped, so they stay separate from the structured rows here
    # and merge later via resolution on real evidence.
    llm_keys = entities - {"Company:Acme Corp", "Product:Widget"}
    assert len(llm_keys) == 2
    assert all(k.startswith(doc.document.id + ":") for k in llm_keys)

    mentions = [r for r in doc.relationships if r.type == "MENTIONS"]
    # Anchor edge to ChipCo; the self-link to "Widget" is skipped.
    assert len(mentions) == 1
    (mention,) = mentions
    assert mention.properties["source_canonical_key"] == "Product:Widget"
    assert mention.properties["target_canonical_key"] in llm_keys


@pytest.mark.asyncio
async def test_text_columns_skips_self_link_when_llm_uses_opaque_id(mapping, fake_writer):
    mapping = RowMapping(
        entities=mapping.entities,
        relationships=mapping.relationships,
        text_columns=[TextColumn("notes", anchor_label="Product")],
        record_id_column=mapping.record_id_column,
    )
    llm = MagicMock()
    llm.ainvoke = AsyncMock(return_value=MagicMock(content='''
    {
        "nodes": [
            {"id": "p1", "label": "Product", "properties": {"name": "Widget"}},
            {"id": "c1", "label": "Company", "properties": {"name": "Widget"}},
            {"id": "c2", "label": "Company", "properties": {"name": "ChipCo"}}
        ],
        "relationships": []
    }
    '''))
    pipeline = _make_pipeline(llm, fake_writer)

    await pipeline.build_from_rows(
        [ROWS[0]],
        mapping,
        metadata={"source": "orders"},
        max_gleanings=0,
        finalize=False,
    )

    doc = fake_writer.write_graph_document.call_args.args[0]
    mentions = [r for r in doc.relationships if r.type == "MENTIONS"]
    # Product p1 ("Widget") is skipped as a self-link, while Company c1 ("Widget")
    # and Company c2 ("ChipCo") keep their anchor links.
    assert len(mentions) == 2
    target_keys = {m.properties["target_canonical_key"] for m in mentions}
    assert not any(":Product:" in key for key in target_keys)


def test_hash_rows_matches_joined_row_text_sha256():
    from recon_graphrag.extraction.structured import row_text
    from recon_graphrag.pipelines._pipeline_helpers import hash_rows

    expected = hashlib.sha256(
        "\n\n".join(row_text(row) for row in ROWS).encode("utf-8")
    ).hexdigest()
    assert hash_rows(ROWS) == expected


@pytest.mark.asyncio
async def test_custom_extraction_schema_constrains_llm_pass(mapping, fake_writer):
    mapping = RowMapping(
        entities=mapping.entities,
        text_columns=[TextColumn("notes", anchor_label="Product")],
    )
    llm = MagicMock()
    llm.ainvoke = AsyncMock(return_value=MagicMock(content='''
    {
        "nodes": [
            {"id": "AX-9", "label": "Component", "properties": {"name": "AX-9"}},
            {"id": "ChipCo", "label": "Company", "properties": {"name": "ChipCo"}}
        ],
        "relationships": []
    }
    '''))
    pipeline = _make_pipeline(llm, fake_writer)

    companies_only = GraphSchema(
        node_types=[NodeType(label="Company")],
        relationship_types=[RelationshipType(label="MENTIONS")],
    )
    await pipeline.build_from_rows(
        [ROWS[0]],
        mapping,
        metadata={"source": "orders"},
        extraction_schema=companies_only,
        max_gleanings=0,
        finalize=False,
    )

    doc = fake_writer.write_graph_document.call_args.args[0]
    keys = {e.canonical_key for e in doc.entities}
    # Component "AX-9" was dropped by the validator against the custom schema.
    assert not any(k.endswith(":Component:AX-9") for k in keys)
    assert any(k.endswith(":Company:ChipCo") for k in keys)


@pytest.mark.asyncio
async def test_build_from_csv_and_sql(tmp_path, mapping, fake_writer):
    pipeline = _make_pipeline(MagicMock(), fake_writer)

    path = tmp_path / "orders.csv"
    path.write_text(
        "order_id,supplier_name,product_name,price\nO-1,Acme Corp,Widget,9.99\n",
        encoding="utf-8",
    )
    result = await pipeline.build_from_csv(path, mapping, finalize=False)
    assert result["extraction"]["document_id"] == _file_doc_id(path)
    assert result["extraction"]["chunks"] == 1

    connection = sqlite3.connect(":memory:")
    connection.execute(
        "CREATE TABLE orders (order_id TEXT, supplier_name TEXT, product_name TEXT, price REAL)"
    )
    connection.execute("INSERT INTO orders VALUES ('O-1', 'Acme Corp', 'Widget', 9.99)")
    result = await pipeline.build_from_sql(
        connection, "SELECT * FROM orders", mapping, finalize=False
    )
    assert result["extraction"]["chunks"] == 1
    connection.close()

    doc = fake_writer.write_graph_document.call_args.args[0]
    product = next(e for e in doc.entities if e.canonical_key == "Product:Widget")
    assert product.properties["unit_price"] == 9.99  # already-typed value passes through


@pytest.mark.asyncio
async def test_build_from_csv_default_identity_uses_canonical_path(
    tmp_path, mapping, fake_writer
):
    pipeline = _make_pipeline(MagicMock(), fake_writer)
    first = tmp_path / "first" / "orders.csv"
    second = tmp_path / "second" / "orders.csv"
    _write_orders(first)
    _write_orders(second, order_id="O-2", supplier_name="Globex", product_name="Gadget")

    first_id = (
        await pipeline.build_from_csv(first, mapping, finalize=False)
    )["extraction"]["document_id"]
    second_id = (
        await pipeline.build_from_csv(second, mapping, finalize=False)
    )["extraction"]["document_id"]
    repeat_id = (
        await pipeline.build_from_csv(first, mapping, finalize=False)
    )["extraction"]["document_id"]

    assert first_id == _file_doc_id(first)
    assert second_id == _file_doc_id(second)
    assert repeat_id == first_id
    assert first_id != second_id

    docs = [call.args[0] for call in fake_writer.write_graph_document.call_args_list]
    assert [doc.document.metadata for doc in docs] == [
        {"source": "orders.csv"}
    ] * 3
    assert all(str(tmp_path) not in repr(doc.document.metadata) for doc in docs)
    assert "_file_document_id" not in docs[0].document.metadata
    assert "_file_document_id" not in docs[0].chunks[0].metadata
    assert docs[0].chunks[0].id == f"{first_id}:row:0"
    assert docs[2].chunks[0].id == f"{first_id}:row:0"


@pytest.mark.asyncio
async def test_build_from_csv_moved_path_gets_new_identity(
    tmp_path, mapping, fake_writer
):
    pipeline = _make_pipeline(MagicMock(), fake_writer)
    original = tmp_path / "orders.csv"
    _write_orders(original)
    original_id = (
        await pipeline.build_from_csv(original, mapping, finalize=False)
    )["extraction"]["document_id"]

    moved = tmp_path / "archive" / "orders.csv"
    moved.parent.mkdir()
    original.rename(moved)
    moved_id = (
        await pipeline.build_from_csv(moved, mapping, finalize=False)
    )["extraction"]["document_id"]

    assert moved_id == _file_doc_id(moved)
    assert moved_id != original_id


class _RecordingWriter:
    def __init__(self):
        self.documents = {}

    def write_graph_document(self, graph_document):
        self.documents[graph_document.document.id] = graph_document
        return {
            "documents": 1,
            "chunks": len(graph_document.chunks),
            "entities": len(graph_document.entities),
            "relationships": len(graph_document.relationships),
        }


@pytest.mark.asyncio
async def test_build_from_csv_update_isolates_same_basename_sources(tmp_path, mapping):
    writer = _RecordingWriter()
    pipeline = _make_pipeline(MagicMock(), writer)
    first = tmp_path / "first" / "orders.csv"
    second = tmp_path / "second" / "orders.csv"
    _write_orders(first, product_name="Widget")
    _write_orders(second, order_id="O-2", supplier_name="Globex", product_name="Gadget")

    await pipeline.build_from_csv(first, mapping, finalize=False)
    await pipeline.build_from_csv(second, mapping, finalize=False)
    _write_orders(first, product_name="Widget Mark II")
    await pipeline.build_from_csv(first, mapping, finalize=False)

    first_id = _file_doc_id(first)
    second_id = _file_doc_id(second)
    assert set(writer.documents) == {first_id, second_id}
    first_products = {
        entity.canonical_key for entity in writer.documents[first_id].entities
        if entity.type == "Product"
    }
    second_products = {
        entity.canonical_key for entity in writer.documents[second_id].entities
        if entity.type == "Product"
    }
    assert first_products == {"Product:Widget Mark II"}
    assert second_products == {"Product:Gadget"}
    assert writer.documents[second_id].chunks[0].id == f"{second_id}:row:0"


@pytest.mark.asyncio
async def test_build_from_csv_explicit_identity_and_source_overrides(
    tmp_path, mapping, fake_writer
):
    pipeline = _make_pipeline(MagicMock(), fake_writer)
    path = tmp_path / "orders.csv"
    _write_orders(path)
    legacy_id = _hashed_doc_id("orders.csv")

    result = await pipeline.build_from_csv(
        path, mapping, metadata={"document_id": legacy_id}, finalize=False
    )
    assert result["extraction"]["document_id"] == legacy_id
    doc = fake_writer.write_graph_document.call_args.args[0]
    assert doc.document.metadata == {
        "document_id": legacy_id,
        "source": "orders.csv",
    }
    assert doc.chunks[0].id == f"{legacy_id}:row:0"

    result = await pipeline.build_from_csv(
        path, mapping, metadata={"source": "logical-orders"}, finalize=False
    )
    assert result["extraction"]["document_id"] == _hashed_doc_id("logical-orders")
    doc = fake_writer.write_graph_document.call_args.args[0]
    assert doc.document.metadata == {"source": "logical-orders"}
    assert doc.chunks[0].id.startswith(_hashed_doc_id("logical-orders") + ":row:")


@pytest.mark.asyncio
async def test_user_private_file_document_id_metadata_is_ordinary(
    tmp_path, mapping, fake_writer
):
    pipeline = _make_pipeline(MagicMock(), fake_writer)
    path = tmp_path / "orders.csv"
    _write_orders(path)

    metadata = {"_file_document_id": "doc:user-value"}
    original = dict(metadata)
    result = await pipeline.build_from_csv(
        path, mapping, metadata=metadata, finalize=False
    )
    assert metadata == original
    assert result["extraction"]["document_id"] == _file_doc_id(path)
    doc = fake_writer.write_graph_document.call_args.args[0]
    assert doc.document.metadata == {
        "source": "orders.csv",
        "_file_document_id": "doc:user-value",
    }

    explicit = {
        "document_id": "doc:explicit",
        "_file_document_id": "doc:user-value",
    }
    explicit_original = dict(explicit)
    result = await pipeline.build_from_csv(
        path, mapping, metadata=explicit, finalize=False
    )
    assert explicit == explicit_original
    assert result["extraction"]["document_id"] == "doc:explicit"
    doc = fake_writer.write_graph_document.call_args.args[0]
    assert doc.document.metadata == {
        "source": "orders.csv",
        "document_id": "doc:explicit",
        "_file_document_id": "doc:user-value",
    }


@pytest.mark.asyncio
async def test_rows_and_sql_do_not_mutate_or_honor_private_metadata(
    mapping, fake_writer
):
    pipeline = _make_pipeline(MagicMock(), fake_writer)
    metadata = {
        "source": "rows",
        "document_id": "doc:explicit",
        "_file_document_id": "doc:user-value",
    }
    original = dict(metadata)
    result = await pipeline.build_from_rows(
        [ROWS[1]], mapping, metadata, finalize=False
    )
    assert metadata == original
    assert result["extraction"]["document_id"] == "doc:explicit"
    doc = fake_writer.write_graph_document.call_args.args[0]
    assert doc.document.metadata == original

    connection = sqlite3.connect(":memory:")
    connection.execute(
        "CREATE TABLE orders (order_id TEXT, supplier_name TEXT, product_name TEXT, price REAL)"
    )
    connection.execute("INSERT INTO orders VALUES ('O-1', 'Acme Corp', 'Widget', 9.99)")
    sql_metadata = {"source": "sql-orders", "_file_document_id": "doc:sql-value"}
    sql_original = dict(sql_metadata)
    result = await pipeline.build_from_sql(
        connection,
        "SELECT * FROM orders",
        mapping,
        metadata=sql_metadata,
        finalize=False,
    )
    connection.close()
    assert sql_metadata == sql_original
    assert result["extraction"]["document_id"] == _hashed_doc_id("sql-orders")
    doc = fake_writer.write_graph_document.call_args.args[0]
    assert doc.document.metadata == sql_original


@pytest.mark.asyncio
async def test_build_from_excel_identity_uses_actual_selected_worksheet(
    tmp_path, mapping, fake_writer
):
    openpyxl = pytest.importorskip("openpyxl")
    path = tmp_path / "orders.xlsx"
    workbook = openpyxl.Workbook()
    first = workbook.active
    first.title = "First"
    first.append(["order_id", "supplier_name", "product_name", "price"])
    first.append(["O-1", "Acme Corp", "Widget", "9.99"])
    second = workbook.create_sheet("Second")
    second.append(["order_id", "supplier_name", "product_name", "price"])
    second.append(["O-2", "Globex", "Gadget", "1.50"])
    workbook.save(path)

    pipeline = _make_pipeline(MagicMock(), fake_writer)
    default_id = (
        await pipeline.build_from_excel(path, mapping, finalize=False)
    )["extraction"]["document_id"]
    first_id = (
        await pipeline.build_from_excel(
            path, mapping, sheet="First", finalize=False
        )
    )["extraction"]["document_id"]
    second_id = (
        await pipeline.build_from_excel(
            path, mapping, sheet="Second", finalize=False
        )
    )["extraction"]["document_id"]

    assert default_id == _file_doc_id(path, "First")
    assert first_id == default_id
    assert second_id == _file_doc_id(path, "Second")
    assert second_id != default_id
    docs = [call.args[0] for call in fake_writer.write_graph_document.call_args_list]
    assert [doc.document.metadata for doc in docs] == [
        {"source": "orders.xlsx"}
    ] * 3

    workbook.active = 1
    workbook.save(path)
    active_id = (
        await pipeline.build_from_excel(path, mapping, finalize=False)
    )["extraction"]["document_id"]
    assert active_id == second_id


@pytest.mark.asyncio
async def test_invalid_mapping_raises_before_any_work(mapping, fake_writer):
    pipeline = _make_pipeline(MagicMock(), fake_writer)
    bad = RowMapping(
        entities=[ColumnEntity(label="P", identity_column="a")],
        relationships=[RowRelationship("P", "REL", "Missing")],
    )
    with pytest.raises(ValueError, match="unknown label"):
        await pipeline.build_from_rows([{"a": "x"}], bad)
    fake_writer.write_graph_document.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["initial", "validation", "continuation"])
async def test_row_text_failure_prevents_direct_and_extracted_row_writes(
    mapping, fake_writer, failure
):
    mapping = RowMapping(
        entities=mapping.entities, relationships=mapping.relationships,
        text_columns=[TextColumn("notes", anchor_label="Product")],
    )
    valid = MagicMock(content='{"nodes": [], "relationships": []}')
    invalid = MagicMock(content='{"nodes": [{"id": "p", "label": "Product", "properties": {"name": []}}]}')
    responses = {
        "initial": [valid, RuntimeError("private provider error")],
        "validation": [valid, invalid],
        "continuation": [
            valid, MagicMock(content="no"), valid,
            MagicMock(content="yes"), MagicMock(content="invalid json"),
        ],
    }[failure]
    llm = MagicMock(ainvoke=AsyncMock(side_effect=responses))
    pipeline = _make_pipeline(llm, fake_writer)
    error = ValueError if failure == "validation" else RuntimeError
    with pytest.raises(error, match=r"document=.*chunk=3"):
        # Neither the direct-only nor the successfully extracted text row may
        # be written when the last row's required text extraction fails.
        await pipeline.build_from_rows(
            [ROWS[1], ROWS[0], ROWS[0]], mapping, metadata={"source": "private-source"},
            extraction_concurrency=1,
            max_gleanings=1 if failure == "continuation" else 0,
        )
    fake_writer.write_graph_document.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["failure", "cancel", "provider-cancel"])
async def test_row_text_tasks_are_drained_without_queued_provider_calls(
    mapping, fake_writer, stop
):
    import asyncio

    mapping = RowMapping(
        entities=mapping.entities,
        text_columns=[TextColumn("notes", anchor_label="Product")],
    )
    started = asyncio.Event()
    trigger = asyncio.Event()
    cleaned = asyncio.Event()
    provider_tasks = []

    async def invoke(prompt):
        provider_tasks.append(asyncio.current_task())
        if len(provider_tasks) == 1:
            await trigger.wait()
            if stop == "provider-cancel":
                raise asyncio.CancelledError
            raise RuntimeError("private provider error")
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            cleaned.set()

    pipeline = _make_pipeline(MagicMock(ainvoke=AsyncMock(side_effect=invoke)), fake_writer)
    build = asyncio.create_task(pipeline.build_from_rows(
        [ROWS[0]] * 3, mapping, extraction_concurrency=2, max_gleanings=0,
    ))
    await asyncio.wait_for(started.wait(), timeout=2)
    if stop == "cancel":
        build.cancel()
    else:
        trigger.set()
    error = RuntimeError if stop == "failure" else asyncio.CancelledError
    with pytest.raises(error):
        await asyncio.wait_for(build, timeout=2)
    assert cleaned.is_set()
    assert len(provider_tasks) == 2
    assert all(task.done() for task in provider_tasks)
    fake_writer.write_graph_document.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["nodes", "relationships"])
async def test_row_text_parser_property_failure_preserves_safe_field_context(
    mapping, fake_writer, kind
):
    import json

    mapping = RowMapping(
        entities=mapping.entities, relationships=mapping.relationships,
        text_columns=[TextColumn("notes", anchor_label="Product")],
    )
    item = (
        {"id": "private-id", "label": "Product"} if kind == "nodes" else
        {"source_id": "private-id", "target_id": "private-id", "type": "SUPPLIES"}
    )
    invalid = MagicMock(content=json.dumps({kind: [{**item, "properties": []}]}))
    llm = MagicMock(ainvoke=AsyncMock(side_effect=[
        MagicMock(content='{"nodes": []}'), invalid,
    ]))
    pipeline = _make_pipeline(llm, fake_writer)
    with pytest.raises(ValueError) as caught:
        await pipeline.build_from_rows(
            [ROWS[1], ROWS[0], ROWS[0]], mapping,
            metadata={"source": "private-source-name"},
            extraction_concurrency=1, max_gleanings=0,
        )
    message = str(caught.value)
    assert "Validation failed (document=" in message
    assert f"chunk=3 field={kind}[0].properties: expected an object" in message
    assert "private-id" not in message
    assert "private-source-name" not in message
    fake_writer.write_graph_document.assert_not_called()


@pytest.mark.asyncio
async def test_row_text_provider_value_error_cannot_supply_parser_field_context(
    mapping, fake_writer
):
    import traceback

    mapping = RowMapping(
        entities=mapping.entities,
        text_columns=[TextColumn("notes", anchor_label="Product")],
    )
    provider_message = "nodes[0].properties: expected an object"
    llm = MagicMock(ainvoke=AsyncMock(side_effect=ValueError(provider_message)))
    pipeline = _make_pipeline(llm, fake_writer)
    with pytest.raises(RuntimeError, match=r"Extraction failed .*document=.*chunk=1") as caught:
        await pipeline.build_from_rows([ROWS[0]], mapping, max_gleanings=0)
    assert provider_message not in "".join(traceback.format_exception(caught.value))
    assert "field=" not in str(caught.value)
    fake_writer.write_graph_document.assert_not_called()


@pytest.mark.asyncio
async def test_build_from_rows_rejects_reserved_metadata_without_writing(mapping):
    store = RealWriterFakeGraphStore()
    pipeline = GraphBuilderPipeline(
        graph_store=store,
        llm=MagicMock(),
        embedder=MagicMock(),
        perform_entity_resolution=False,
        embed_entities=False,
        summarize_descriptions=False,
    )

    with pytest.raises(ValueError, match="DocumentRecord.metadata"):
        await pipeline.build_from_rows(
            [dict(row, notes="") for row in ROWS],
            mapping,
            metadata={"source": "orders", "id": "O-1"},
        )

    assert store.queries == []


@pytest.mark.asyncio
async def test_conflicting_name_rows_are_reported_before_write(fake_writer):
    mapping = RowMapping(entities=[ColumnEntity("Person", "name", {"contact": "contact"})])
    pipeline = _make_pipeline(MagicMock(), fake_writer)
    result = await pipeline.build_from_rows(
        [{"name": "Alice", "contact": "one"}, {"name": "Alice", "contact": "two"}],
        mapping, metadata={"source": "contacts"}, finalize=False,
    )
    doc = fake_writer.write_graph_document.call_args.args[0]
    assert len(doc.entities) == 2
    assert {e.properties["contact"] for e in doc.entities} == {"one", "two"}
    assert result["extraction"]["assembly_review_groups"] == doc.assembly_review_groups
    assert doc.assembly_review_groups[0]["decision"] == "blocked"


@pytest.mark.asyncio
async def test_structured_custom_identity_retains_conflicts_and_unions_schema_lists(fake_writer):
    mapping = RowMapping(entities=[ColumnEntity(
        "Person", "identifier", {"name": "name", "contact": "contact", "tags": "tags"},
        types={"tags": "LIST"}, identity_property="identifier",
    )])
    pipeline = _make_pipeline(MagicMock(), fake_writer)
    result = await pipeline.build_from_rows([
        {"identifier": "1", "name": "Alice", "contact": "one", "tags": ["a"]},
        {"identifier": "1", "name": "Alice", "contact": "two", "tags": ["b"]},
        {"identifier": "2", "name": "Alice", "contact": "three", "tags": ["c"]},
    ], mapping, metadata={"source": "contacts"}, finalize=False)
    doc = fake_writer.write_graph_document.call_args.args[0]
    assert {e.canonical_key for e in doc.entities} == {"Person:1", "Person:2"}
    assert doc.entities[0].properties["tags"] == ["a", "b"]
    assert doc.entities[0].properties["contact"] == "one"
    assert result["extraction"]["assembly_review_groups"][0]["decision"] == "identity_retained"


@pytest.mark.asyncio
async def test_extraction_override_does_not_replace_direct_assembly_rules(fake_writer):
    from recon_graphrag.extraction.schema import PropertyType
    from recon_graphrag.extraction.types import (
        ExtractedNode,
        GraphExtraction,
    )

    mapping = RowMapping(entities=[ColumnEntity(
        "Person", "identifier", {"name": "name", "tags": "tags"},
        types={"tags": "LIST"}, identity_property="identifier",
    )], text_columns=[TextColumn("notes")])
    override = GraphSchema([
        NodeType("Person", properties=[PropertyType("tags", "STRING"), PropertyType("external_id")],
                 identity_property="external_id"),
        NodeType("Other", properties=[PropertyType("other_id")], identity_property="other_id"),
    ], [])
    pipeline = _make_pipeline(MagicMock(), fake_writer)
    pipeline._extract_chunk = AsyncMock(return_value=(GraphExtraction(nodes=[
        ExtractedNode("llm-other", "Other", {"other_id": "X"}),
    ]), []))
    await pipeline.build_from_rows([
        {"identifier": "1", "name": "Alice", "tags": ["a"], "notes": "first"},
        {"identifier": "1", "name": "Alice", "tags": ["b"], "notes": "second"},
    ], mapping, extraction_schema=override, finalize=False)
    assert all(call.args[2] is override for call in pipeline._extract_chunk.call_args_list)
    doc = fake_writer.write_graph_document.call_args.args[0]
    person = next(e for e in doc.entities if e.type == "Person")
    assert person.canonical_key == "Person:1"
    assert person.properties["tags"] == ["a", "b"]
    assert next(e for e in doc.entities if e.type == "Other").canonical_key == "Other:X"


@pytest.mark.asyncio
async def test_implicit_typed_row_identity_matches_llm_identity(fake_writer):
    from recon_graphrag.extraction.schema import PropertyType
    from recon_graphrag.extraction.types import (
        ExtractedNode,
        GraphExtraction,
    )

    mapping = RowMapping([ColumnEntity(
        "Thing", "key", types={"record_key": "INTEGER"}, identity_property="record_key",
    )], text_columns=[TextColumn("notes")])
    pipeline = _make_pipeline(MagicMock(), fake_writer)
    pipeline._extract_chunk = AsyncMock(return_value=(GraphExtraction(nodes=[
        ExtractedNode("llm", "Thing", {"record_key": 1}),
    ]), []))
    await pipeline.build_from_rows(
        [{"key": "01", "notes": "same identifier"}], mapping, finalize=False,
    )
    schema = pipeline._extract_chunk.call_args.args[2]
    node_type = schema.get_node_type("Thing")
    assert node_type is not None
    assert PropertyType("record_key", "INTEGER") in node_type.properties
    doc = fake_writer.write_graph_document.call_args.args[0]
    (entity,) = doc.entities
    assert entity.canonical_key == "Thing:1"
    assert entity.properties["record_key"] == 1
    assert len(entity.description_observations) == 2


@pytest.mark.asyncio
async def test_row_text_serialization_matches_structured_values_and_ids(fake_writer):
    """Chunk text and hash-derived IDs must use the exact same serialization."""
    from datetime import datetime

    from recon_graphrag.extraction.structured import row_text as serialize_row

    rows = [
        {
            "name": "Widget",
            "tags": ["a", "b"],
            "meta": {"k": 1},
            "flag": True,
            "when": datetime(2024, 1, 2, 3, 4, 5),
            "empty": "  ",
            "none": None,
        },
        {
            "name": " x ",
            "tags": [],
            "meta": {},
            "flag": False,
            "when": "2024-01-02",
            "empty": "",
            "none": None,
        },
    ]
    mapping = RowMapping(
        entities=[ColumnEntity(label="Thing", identity_column="name")]
    )
    pipeline = _make_pipeline(MagicMock(), fake_writer)

    await pipeline.build_from_rows([dict(row) for row in rows], mapping)

    doc = fake_writer.write_graph_document.call_args.args[0]
    expected_texts = [serialize_row(row) for row in rows]
    assert [chunk.text for chunk in doc.chunks] == expected_texts
    assert [chunk.id for chunk in doc.chunks] == [
        f"{doc.document.id}:row:{index}" for index in range(len(rows))
    ]
    assert doc.document.id == _hashed_doc_id("\n\n".join(expected_texts))


class _StatefulCell:
    """Non-string cell whose formatting changes between calls."""

    def __init__(self, values):
        self.values = list(values)
        self.calls = 0

    def __str__(self):
        value = self.values[self.calls]
        self.calls += 1
        if isinstance(value, Exception):
            raise value
        return value


@pytest.mark.asyncio
async def test_unmapped_stateful_cell_is_formatted_for_text_and_chunk(
    fake_writer,
):
    """Both serializations are observable; reuse would change existing behavior."""
    cell = _StatefulCell(["first", "second"])
    mapping = RowMapping(
        entities=[ColumnEntity(label="Thing", identity_column="name")]
    )
    pipeline = _make_pipeline(MagicMock(), fake_writer)

    await pipeline.build_from_rows([{"name": "Widget", "extra": cell}], mapping)

    doc = fake_writer.write_graph_document.call_args.args[0]
    assert cell.calls == 2
    assert doc.chunks[0].text == "name: Widget\nextra: second"
    assert doc.document.id == _hashed_doc_id("name: Widget\nextra: first")


@pytest.mark.asyncio
async def test_stateful_cell_second_format_failure_prevents_writes(fake_writer):
    cell = _StatefulCell(["first", ValueError("cannot format twice")])
    mapping = RowMapping(
        entities=[ColumnEntity(label="Thing", identity_column="name")]
    )
    pipeline = _make_pipeline(MagicMock(), fake_writer)

    with pytest.raises(ValueError, match="cannot format twice"):
        await pipeline.build_from_rows([{"name": "Widget", "extra": cell}], mapping)

    assert cell.calls == 2
    fake_writer.write_graph_document.assert_not_called()
