from rich.columns import Columns
from rich.console import Console, Group
from rich.panel import Panel

from src.pipelines.denseRAG import MistralRAG
from src.datasets.datasets import load_dataset

console = Console()

DATASETS = ["paulgrahamQA", "lafontaineQA"]


def test_mistral_rag():
    """Test MistralRAG on multiple datasets and display Q&A with retrieved chunks."""
    rag = MistralRAG(chunk_size=2048, top_k=4)
    console.print("[bold orange_red1]Testing Mistral RAG[/bold orange_red1]")

    for dataset_name in DATASETS:
        console.print(f"\n[bold cyan]Testing on dataset: {dataset_name}[/bold cyan]")

        try:
            dataset = load_dataset(dataset_name)
            if not dataset:
                console.print(f"[red]Failed to load dataset: {dataset_name}[/red]")
                continue
        except Exception as e:
            console.print(f"[red]Error loading dataset {dataset_name}: {e}[/red]")
            continue

        try:
            # Load documents first to check what's being indexed
            from src.datasets.datasets import load_documents_from_dataset

            documents = load_documents_from_dataset(dataset_name, verbose=False)
            console.print(
                f"[dim]Loaded {len(documents)} documents: {[f'Doc {d.id} ({d.title})' for d in documents]}[/dim]"
            )

            documents = load_documents_from_dataset(dataset_name, verbose=False)
            if not documents:
                raise ValueError(f"No documents found for dataset '{dataset_name}'.")
            rag.initialize_from_documents(documents)

            # Check how many chunks were indexed
            total_chunks = len(rag.indexer_retriever._stored_chunks)  # type: ignore # TODO why is there _stored_chunks in the indexer_retriever
            console.print(f"[dim]Indexed {total_chunks} total chunks[/dim]")

        except Exception as e:
            console.print(f"[red]Error creating index for {dataset_name}: {e}[/red]")
            import traceback

            console.print(traceback.format_exc())
            continue

        questions = dataset.sample_question(k=1)
        if not questions:
            console.print(f"[yellow]No questions found in {dataset_name}[/yellow]")
            continue

        question = questions[0]

        try:
            # Retrieve chunks first
            retrieved_chunks = rag.indexer_retriever.retrieve(question.question)

            # Also check what chunks contain the expected text (for debugging)
            query_lower = question.question.lower()
            if "patience" in query_lower or "longueur" in query_lower:
                console.print(
                    "[dim]Searching for chunks containing 'Patience' or 'longueur'...[/dim]"
                )
                matching_chunks = []
                for i, chunk in enumerate(rag.indexer_retriever._stored_chunks):  # type: ignore
                    content = chunk.get_content().lower()
                    if "patience" in content or "longueur" in content:
                        doc_id = getattr(chunk, "document_id", None)
                        page = (
                            getattr(chunk, "page_span", [None])[0]
                            if hasattr(chunk, "page_span") and chunk.page_span
                            else None
                        )
                        matching_chunks.append(
                            (i, doc_id, page, chunk.get_content()[:150])
                        )
                if matching_chunks:
                    console.print(
                        f"[dim]Found {len(matching_chunks)} chunks containing 'Patience' or 'longueur':[/dim]"
                    )
                    for idx, doc_id, page, preview in matching_chunks[:5]:
                        console.print(
                            f"[dim]  - Index {idx}, Doc {doc_id}, Page {page}: {preview}...[/dim]"
                        )
                else:
                    console.print(
                        "[yellow]No chunks found containing 'Patience' or 'longueur'![/yellow]"
                    )

            # Get answer
            if hasattr(rag, "retrieve"):
                raise NotImplementedError(
                    "This place needs to be fixed because rag.retrieve does not exist..."
                )  # TODO
                answer = rag.retrieve(question)
                answer_text = answer.answer
            else:
                from src.document_models import RagAnswer

                answer_str = rag.answer_question(question.question)
                answer = RagAnswer(answer=answer_str, retrieved_chunks=[])
                answer_text = answer.answer

            # Create question + answer sub-panel (full width)
            qa_content = f"[bold]Question:[/bold]\n{question.question}\n\n"
            qa_content += f"[bold]Answer:[/bold]\n{answer_text}"

            qa_panel = Panel(
                qa_content,
                title="[bold]Question & Answer[/bold]",
                border_style="blue",
                expand=True,
            )

            # Create panels for all chunks (truncated to 100 chars)
            chunk_panels = []
            if retrieved_chunks:
                for i, chunk in enumerate(retrieved_chunks, 1):
                    # Get chunk labels
                    labels = chunk.get_labels()
                    labels_str = ", ".join(labels) if labels else "No labels"

                    # Create header with chunk number and labels
                    chunk_header = f"Chunk {i}"
                    if labels:
                        chunk_header += f" | Labels: {labels_str}"

                    # Get chunk content and truncate to 100 characters
                    content = chunk.get_content()
                    truncated_content = (
                        content[:100] + "..." if len(content) > 100 else content
                    )

                    # Create panel for this chunk
                    chunk_panel = Panel(
                        truncated_content,
                        title=f"[bold]{chunk_header}[/bold]",
                        border_style="yellow",
                        expand=True,
                    )
                    chunk_panels.append(chunk_panel)

            # Create content for main panel: QA panel + chunk panels in 2-column grid
            main_content_items = [qa_panel]

            if chunk_panels:
                # If odd number, pad with empty panel
                if len(chunk_panels) % 2 == 1:
                    chunk_panels.append(Panel("", border_style="dim"))

                # Group panels in pairs for 2-column layout
                for i in range(0, len(chunk_panels), 2):
                    columns = Columns(
                        [chunk_panels[i], chunk_panels[i + 1]], equal=True, expand=True
                    )
                    main_content_items.append(columns)  # type: ignore #TODO check type error?
            else:
                main_content_items.append(
                    Panel("[dim]No chunks retrieved[/dim]", border_style="dim")
                )

            # Create main panel containing all sub-panels
            main_panel_content = Group(*main_content_items)

            # Display main panel (expands to full width)
            console.print(
                Panel(
                    main_panel_content,
                    title=f"[bold green]{dataset_name}[/bold green]",
                    border_style="green",
                    expand=True,
                )
            )

        except Exception as e:
            console.print(f"[red]Error retrieving answer: {e}[/red]")
            import traceback

            console.print(traceback.format_exc())


if __name__ == "__main__":
    test_mistral_rag()
