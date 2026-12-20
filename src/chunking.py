import tiktoken

def chunk_text(text, tokenizer, max_tokens=512, overlap=50):
    words = text.split()
    chunks = []
    current_chunk = []
    current_len = 0

    for word in words:
        tokens_count = len(tokenizer.encode(word + " "))
        if current_len + tokens_count > max_tokens:
            chunks.append(" ".join(current_chunk))
            current_chunk = current_chunk[-overlap:]  # keep overlap tokens
            current_len = sum(len(tokenizer.encode(w + " ")) for w in current_chunk)
        current_chunk.append(word)
        current_len += tokens_count

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks

