from src.models import Chunk, MinimalSource

class SourceResolverr:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks: list[Chunk] = chunks
        self.chunk_lookup: dict[tuple[str, int , int], Chunk] = {}
        for chunk in self.chunks:
            start_char = chunk.source.first_character_index
            last_char = chunk.source.last_character_index
            chunk_file_path = chunk.source.file_path
            self.chunk_lookup[(chunk_file_path, start_char, last_char)] = chunk

    def resolve(self, source: MinimalSource) -> Chunk:
        chunk = self.chunk_lookup.get((source.file_path, source.first_character_index, source.last_character_index))
        if chunk is None:
            raise ValueError(f"Inccorect source data. path: {source.file_path}, start {source.first_character_index}, last: {source.last_character_index}")
        return chunk