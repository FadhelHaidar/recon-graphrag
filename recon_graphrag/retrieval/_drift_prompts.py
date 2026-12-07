"""Prompt templates for DRIFT search."""

PRIMER_PROMPT = """\
You are answering a question using community reports from a knowledge graph.

## Question
{query}
{conversation_history}
## Community Reports
{report_context}

## Instructions
1. Answer the question using ONLY information from the reports above.
2. Rate your confidence from 0 to 100.
3. Generate up to 3 follow-up questions that would help refine the answer.
4. Cite report IDs you used.
5. For each reference, `target_type` must be one of entity, claim, relationship,
   and `target_id` must be an id copied exactly from the reports above. Omit any
   reference you cannot match to an id.
6. Return valid JSON only.

JSON format:
{{
  "answer": "Your initial answer...",
  "score": 75,
  "follow_ups": ["follow-up question 1", "follow-up question 2"],
  "report_ids": ["report:0:0"],
  "references": [
    {{"target_id": "<id copied from the reports>", "target_type": "entity"}}
  ]
}}

If the reports contain no relevant information, set score to 0 and
answer to "No relevant information found."
"""

PRIMER_REPORT_KEY_INSTRUCTION = """\
Some reports above use temporary keys. Use these keys only in the
`report_ids` JSON field. Do not copy a temporary key into `answer` or
`follow_ups`; refer to the report in prose instead.
"""

ACTION_PROMPT = """\
You are refining an answer using local graph context.

## Original Question
{query}
{conversation_history}
## Follow-up Question
{action_query}

## Parent Answer
{parent_answer}

## Local Context
{local_context}

## Instructions
1. Answer the follow-up question using ONLY the local context above.
2. Rate your confidence from 0 to 100.
3. Generate up to 2 additional follow-up questions if the context suggests
   new angles worth exploring.
4. For each reference, `target_type` must be one of entity, claim, relationship,
   and `target_id` must be an id copied exactly from the local context above.
   Omit any reference you cannot match to an id; never cite a description.
5. Return valid JSON only.

JSON format:
{{
  "answer": "Your refined answer...",
  "score": 60,
  "follow_ups": ["new follow-up 1"],
  "references": [
    {{"target_id": "<id copied from the local context>", "target_type": "entity"}}
  ]
}}

If the context doesn't help, set score to 0.
"""

REDUCE_PROMPT = """\
You are synthesizing multiple partial answers into a comprehensive final answer.

## Original Question
{query}
{conversation_history}
## Partial Answers (sorted by confidence)
{action_context}

## Instructions
1. Combine these partial answers into one coherent, comprehensive answer.
2. Remove redundancy and resolve contradictions.
3. Preserve specific details and cite sources where appropriate.
4. If no partial answers contain relevant information, say so.

Final Answer:"""

REPAIR_PROMPT = """\
Your previous response had invalid JSON. Fix it and return valid JSON.

## Errors
{errors}

## Your previous response
{raw_content}

Return ONLY valid JSON. Do not include markdown fences.
"""

HYDE_PROMPT = """\
You are writing a hypothetical community report that answers the following question.
Write the report in the same style as the example report below.

## Question
{query}

## Example Report Style
{template_report}

Write a hypothetical report that answers the question above. Be specific and detailed.
Return only the report text, no JSON formatting.

Hypothetical Report:"""

FALLBACK_ANSWER_PROMPT = """Answer the query using the local graph findings.

Query: {query}

=== Local Findings ===
{context}

Answer:"""
