from transformers import pipeline

def summarize_text(text, max_length=120, min_length=30):
    # Load pre-trained summarization pipeline
    summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
    # Run summarization
    summary = summarizer(
        text, 
        max_length=max_length,
        min_length=min_length,
        do_sample=False
    )
    return summary[0]['summary_text']

if __name__ == "__main__":
    # Example: Input lengthy article
    input_text = """The formation of emeralds occurs deep within the Earth's crust under intense pressure and heat, typically in hydrothermal veins where mineral-rich fluids create perfect conditions for crystallization. These gemstones crystallize in a hexagonal system, forming six-sided prismatic structures that showcase nature's geometric precision. The chemical composition consists primarily of beryllium aluminum cyclosilicate, with the distinctive green coloration resulting from chromium and vanadium trace elements embedded within the crystalline lattice
    """
    print("=== Original Article ===")
    print(input_text)
    print("\n=== Summary ===")
    print(summarize_text(input_text))
