# 💼 Stetson Law OCPD Assistant

A Streamlit chatbot tailored for Stetson University College of Law's Office of Career and Professional Development (OCPD). The assistant grounds every response on the official OCPD website by combining OpenAI's GPT models with embeddings generated from scraped site content.

## Features

- 🔍 Retrieval-augmented responses that cite the most relevant sections of the OCPD site.
- 📁 Supports both locally scraped datasets and uploaded JSON files.
- 🧹 Built-in conversation reset and transparent source snippets for each answer.
- 🕸️ Includes a standalone scraper to collect and chunk content from `connect.stetson.edu`.

## Getting started

1. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

2. **Collect the OCPD content** (only required once or whenever the site changes):

   ```bash
   python scripts/ocpd_scraper.py
   ```

   The command saves a chunked JSON corpus to `data/stetson_ocpd_pages.json`. If the environment blocks outbound network traffic, run this command locally and copy the resulting file into the `data/` directory.

3. **Run the assistant**

   ```bash
   streamlit run streamlit_app.py
   ```

4. **Provide your OpenAI API key** inside the app to enable embeddings and chat completions.

## Data format

The assistant expects a JSON array of objects with the following keys:

```json
{
  "title": "Page title or heading",
  "url": "https://…",
  "content": "Cleaned and chunked text for that section"
}
```

The included `data/sample_ocpd_pages.json` is a placeholder that demonstrates the structure. Replace it with the scraper output for production use.

## Troubleshooting

- If embeddings need to be rebuilt (for example, after updating the dataset), simply restart the Streamlit app or use the sidebar uploader to provide a fresh JSON file.
- In restricted environments where the scraper cannot reach the website, run it from a machine with internet access and move the resulting JSON file into the `data/` directory before launching the app.

## License

This project is distributed under the terms of the [MIT License](LICENSE).
