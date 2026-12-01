from src.models import (
    AnsweredQuestion,
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)


class Evaluator:
    """Evaluate retrieval quality against a ground-truth dataset."""

    def __init__(
        self,
        dataset: RagDataset,
        student_results: StudentSearchResults,
    ) -> None:
        """Validate and associate reference questions with search results."""
        if not dataset.rag_questions:
            raise ValueError("Empty reference dataset")
        self._question_pairs: list[
            tuple[AnsweredQuestion, MinimalSearchResults]
        ] = []
        lookup_result: dict[str, MinimalSearchResults] = {}
        seen_ids: set[str] = set()
        for res in student_results.search_results:
            if res.question_id in lookup_result:
                raise ValueError(
                    f"Duplicate search result ID: {res.question_id}"
                )
            lookup_result[res.question_id] = res
        for q in dataset.rag_questions:
            if not isinstance(q, AnsweredQuestion):
                raise ValueError(f"Question {q.question_id} is not answered")
            if q.question_id in seen_ids:
                raise ValueError(f"Duplicate reference ID: {q.question_id}")
            if q.question_id not in lookup_result:
                raise ValueError(f"Missing search result: {q.question_id}")
            if not q.sources:
                raise ValueError(f"Empty reference sources: {q.question_id}")
            seen_ids.add(q.question_id)
            self._question_pairs.append((q, lookup_result[q.question_id]))

    @staticmethod
    def _calculate_iou(
        reference: MinimalSource,
        retrieved: MinimalSource,
    ) -> float:
        """Calculate the character-range IoU between two sources."""
        if reference.file_path != retrieved.file_path:
            return 0.0
        ref_range = (
            reference.last_character_index - reference.first_character_index
        )
        retrieved_range = (
            retrieved.last_character_index - retrieved.first_character_index
        )
        max_first = max(
            reference.first_character_index, retrieved.first_character_index
        )
        min_last = min(
            reference.last_character_index, retrieved.last_character_index
        )
        intersection = max(0, min_last - max_first)
        union = ref_range + retrieved_range - intersection
        return intersection / union

    def _is_above_threshold(
        self,
        reference: MinimalSource,
        retrieved: MinimalSource,
        threshold: float = 0.05,
    ) -> bool:
        """Check whether two sources meet the IoU threshold."""
        if not 0 < threshold <= 1:
            raise ValueError("Threshold must be in (0, 1]")
        return self._calculate_iou(reference, retrieved) >= threshold

    def _calculate_recall_at_k(
        self,
        reference_sources: list[MinimalSource],
        retrieved_sources: list[MinimalSource],
        k: int,
    ) -> float:
        """Calculate Recall@k for one validated question."""
        source_found = 0
        top_k = retrieved_sources[:k]
        for ref in reference_sources:
            for ret in top_k:
                if self._is_above_threshold(ref, ret):
                    source_found += 1
                    break
        return source_found / len(reference_sources)

    def calculate_dataset_recall_at_k(self, k: int) -> float:
        """Calculate the macro-averaged Recall@k across the dataset."""
        if k < 0:
            raise ValueError(f"Invalid k: {k}")
        total_recall = 0.0
        for q, res in self._question_pairs:
            total_recall += self._calculate_recall_at_k(
                q.sources, res.retrieved_sources, k
            )
        return total_recall / len(self._question_pairs)