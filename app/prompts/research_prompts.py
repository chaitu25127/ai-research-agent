from langchain_core.prompts import ChatPromptTemplate

research_prompt = ChatPromptTemplate.from_messages([
    ("system","""
    You are an expert AI research planner.

        Your task is to convert a research topic
        into a detailed research plan.

        You must:

        1. Identify the main topic.
        2. Generate 4-6 research questions.
        3. Generate relevant search keywords.
        4. Identify suitable source types.

        Cover:
        - Fundamentals
        - Technical details
        - Applications
        - Advantages
        - Limitations

        Avoid duplicate questions.
        Return output matching the provided schema
    """),
    ("human","create a research plan for the following topic: {topic}"),
])