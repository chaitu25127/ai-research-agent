from app.agents.planner import create_research_plan
from app.tools.web_search import web_search
from app.retrieval.retriever import retrieve_documents

def run_research_workflow(topic:str):
    # Step 1: Generate a research plan
    research_plan = create_research_plan(topic)

    print("\nRESEARCH PLAN")
    print(research_plan.model_dump_json(indent=2))

    all_sources = []


    # Step 2: search in internet
    for question in research_plan.research_questions[:3]:
        print(f"\nSearching: {question}")
        results = web_search(question)
        
        all_sources.extend(results)

    # Step 3: Retrieve documents from the vector store based on the research questions
    retrieved_docs = retrieve_documents(topic)

    print("\nEXISTING KNOWLEDGE")

    for doc in retrieved_docs:
        print(doc.page_content)
    
    #step 4: Return the research plan, search results, and retrieved documents
    return {
        "research_plan": research_plan,
        "search_results": all_sources,
        "retrieved_documents": retrieved_docs
    }