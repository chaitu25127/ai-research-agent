from app.orchestration.workflow import run_research_workflow

def main():

    topic = input("Enter the research topic: ")

    results = run_research_workflow(topic)

    print("\nResearch completed. Here are the results:")

    print("Research questions:",
          len(results["research_plan"].research_questions))

    print("Search results:", len(results["search_results"]))
    print("Retrieved documents:", len(results["retrieved_documents"])) 


if __name__ == "__main__":
    main()