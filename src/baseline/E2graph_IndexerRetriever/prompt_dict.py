Prompts = {
    "summarize_details": """You are a helpful assistant that summarizes the details of a text. The summary should include the main characters, the main plot and some other relevant details. You need to return the summary in a concise manner without any additional fictive information. You should not return anything more than the pure summary of the information contained within the texts. The length of the summary should be about 1000 tokens. Do not return verbose, explanatory information beyond the summary itself.
Here is the content:
Content: {content}
Summary: """,
    "summarize_summary": """You are a helpful assistant that further summarizes the summaries of a text. You need to summarize the summaries in a concise manner, keeping the most relevant parts. You should not return anything more than the pure summary of the information contained within the texts. The length of the summary should be about 1000 tokens. Do not return verbose, explanatory information beyond the summary itself.
Here are the summaries:
Summary: {summary}
Summary: """,
    "QA_prompt_options": """You are a helpful assistant, you are given a question, please answer the question based on the given evidences. The answer should be an option among "A", "B", "C", and "D" that supported by the given evidences and matches the question. You should not assume any information beyond the evidence. You should only output the option. The format of the Evidence is keyEntity1_keyEntity2: Related chunks, which means the related chunks contain the information of the relationship between keyEntity1 and keyEntity2, where keyEntity1 and keyEntity2 are the entities in the question.

Question: {question}
Evidence: {evidence}

Answer: """,
    "QA_prompt_answer": """You are a helpful assistant, you are given a question, please answer the question based on the given evidences. The answer should be a short sentence that supported by the given edidences and matches the requirements of the question. You should not assume any information beyond the evidence. You should only output the answer. The format of the Evidence is keyEntity1_keyEntity2: Related chunks, which means the related chunks contain the information of the relationship between keyEntity1 and keyEntity2, where keyEntity1 and keyEntity2 are the entities in the question.

Question: {question}
Evidence: {evidence}

Answer: """,
}
