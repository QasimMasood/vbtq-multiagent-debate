import os
from openai import OpenAI
import json
import numpy as np
import random
from datasets import load_dataset

def construct_message(agents, question, idx):
    if len(agents) == 0:
        return {"role": "user", "content": "Can you double check that your answer is correct. Please reiterate your answer, with your final answer a single numerical number, in the form \\boxed{{answer}}."}

    prefix_string = "These are the solutions to the problem from other agents: "

    for agent in agents:
        agent_response = agent[idx]["content"]
        response = "\n\n One agent solution: ```{}```".format(agent_response)

        prefix_string = prefix_string + response

    prefix_string = prefix_string + """\n\n Using the solutions from other agents as additional information, can you provide your answer to the math problem? \n The original math problem is {}. Your final answer should be a single numerical number, in the form \\boxed{{answer}}, at the end of your response.""".format(question)
    return {"role": "user", "content": prefix_string}


def construct_assistant_message(completion):
    content = completion.choices[0].message.content or ""
    return {"role": "assistant", "content": content}


def read_jsonl(path: str):
    with open(path) as fh:
        return [json.loads(line) for line in fh.readlines() if line]

if __name__ == "__main__":
    client = OpenAI(
        base_url=os.environ["VLLM_BASE_URL"],
        api_key=os.getenv("VLLM_API_KEY", "EMPTY"),
    )

    agents = 3
    rounds = 3
    random.seed(0)

    generated_description = {}

    subset_path = "gsm/fixed_gsm8k_test_100_seed0.json"

    if os.path.exists(subset_path):
        with open(subset_path, "r", encoding="utf-8") as f:
            questions = json.load(f)
    else:
        questions = list(load_dataset("openai/gsm8k", "main", split="test"))
        random.shuffle(questions)
        questions = questions[:100]

        with open(subset_path, "w", encoding="utf-8") as f:
            json.dump(questions, f, indent=2)

    for data in questions[:100]:
        question = data['question']
        answer = data['answer']

        agent_contexts = [[{"role": "user", "content": """Can you solve the following math problem? {} Explain your reasoning. Your final answer should be a single numerical number, in the form \\boxed{{answer}}, at the end of your response. """.format(question)}] for agent in range(agents)]

        for round in range(rounds):
            for i, agent_context in enumerate(agent_contexts):

                if round != 0:
                    agent_contexts_other = agent_contexts[:i] + agent_contexts[i+1:]
                    message = construct_message(agent_contexts_other, question, 2*round - 1)
                    agent_context.append(message)

                completion = client.chat.completions.create(
                    model=os.getenv("VLLM_MODEL", "Qwen/Qwen2.5-7B-Instruct"),
                    messages=agent_context,
                    n=1,
                )
                assistant_message = construct_assistant_message(completion)
                agent_context.append(assistant_message)

        generated_description[question] = {
            "ground_truth": answer,
            "answers_by_round": [
                {
                    f"agent_{i + 1}": agent_contexts[i][2 * r + 1]["content"]
                    for i in range(agents)
                }
                for r in range(rounds)
            ],
            "conversations": agent_contexts,
        }

    json.dump(generated_description, open("gsm_{}_{}.json".format(agents, rounds), "w"))

