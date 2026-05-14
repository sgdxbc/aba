from collections import defaultdict
from os import environ
import asyncio
from typing import Optional
import json
import time

from dotenv import load_dotenv
from openai import AsyncOpenAI
from pydantic import BaseModel
from datasets import load_dataset

load_dotenv()

gateway_url = f"https://gateway.ai.cloudflare.com/v1/{environ.get('CLOUDFLARE_ACCOUNT_ID')}/{environ.get('CLOUDFLARE_GATEWAY_ID')}/openai"
client = AsyncOpenAI(api_key=environ.get("CLOUDFLARE_API_TOKEN"), base_url=gateway_url)


class RoundResponse(BaseModel):
    proposal: Optional[str]
    vote: Optional[int]


model = "gpt-5.4-mini"


class Agent:
    def __init__(self, index, input, responses):
        self.index = index
        self.input = input
        self.responses = responses
        self.round_announcements = asyncio.Queue()

    async def run(self):
        instructions = f"You are an assistant solving problems and reviewing proposed solutions. Next, you will be given a problem to solve, and you should propose a solution. Then, in each round, you will receive a set of proposals (including your own). Your task is to determine the most correct possible solution with the help of these proposals. If you think there cannot be a more correct proposal then one of the given proposals, you should vote for it by specifying its ID as the `vote` field in your response. Otherwise, you should propose a more correct solution by specifying it in the `proposal` field of your response, which will replace your current proposal. You should only vote for a proposal if you think it is the most correct solution of all possible solutions, not only the proposals you receive. If you choose to not vote, you must propose a more correct solution than all of the given ones; if you cannot, then you must vote. The given proposals are not necessarily correct, and you should ignore them if you think they are wrong. You should only consider them as potentially helpful hints. If you think there are multiple equally good solutions to vote, vote for the one with the smallest ID."
        round = 0
        history = [{"role": "user", "content": self.input}]
        last_proposal = None
        while True:
            print(f"* Agent {self.index} starting round {round}")

            num_retries = 3
            while True:
                response = await client.responses.parse(
                    model=model,
                    instructions=instructions,
                    input=history,
                    text_format=RoundResponse,
                )
                output = response.output_parsed
                if output.proposal or output.vote is not None:
                    break
                num_retries -= 1
                assert (
                    num_retries
                ), "Agent failed to produce a valid proposal or vote after multiple attempts"
            if output.proposal:
                print(f"* Round {round} Agent {self.index} proposed: {output.proposal}")
            if output.vote is not None:
                print(f"* Round {round} Agent {self.index} voted for: {output.vote}")
            response = {
                "round": round,
                "index": self.index,
                "proposal": output.proposal or last_proposal,
                "vote": output.vote,
            }
            assert response["proposal"] is not None, "Proposal cannot be None"
            await self.responses.put(response)
            if output.proposal:
                last_proposal = output.proposal

            round_announcement = await self.round_announcements.get()
            history.append({"role": "user", "content": round_announcement})
            round += 1


class Fabric:
    def __init__(self, num_faulty_agents):
        self.num_faulty_agents = num_faulty_agents
        self.round_announcements_list = []
        self.responses = asyncio.Queue()

    def add_agent(self, round_announcements):
        self.round_announcements_list.append(round_announcements)

    async def run(self):
        round = 0
        round_proposals = {}
        proposals = []
        round_votes = defaultdict(int)
        while True:
            response = await self.responses.get()
            if response["vote"] is not None:
                round_votes[response["round"] - 1, response["vote"]] += 1
                if (
                    round_votes[response["round"] - 1, response["vote"]]
                    >= 2 * self.num_faulty_agents + 1
                ):
                    return proposals[response["round"] - 1][response["vote"]]

            if response["round"] == round:
                round_proposals[response["index"]] = response["proposal"]
                if len(round_proposals) >= 2 * self.num_faulty_agents + 1:
                    round += 1
                    print(f"** Fabric entering round {round}")
                    for round_announcements in self.round_announcements_list:
                        await round_announcements.put(
                            "\n".join(
                                f"ID {index}\n{proposal}"
                                for index, proposal in round_proposals.items()
                            )
                        )
                    proposals.append(round_proposals)
                    round_proposals = {}


num_faulty_agents = 3


async def solve(input):
    fabric = Fabric(num_faulty_agents)
    agent_tasks = []
    output = [None]
    async with asyncio.TaskGroup() as tg:
        for i in range(3 * num_faulty_agents + 1):
            agent = Agent(i, input, fabric.responses)
            fabric.add_agent(agent.round_announcements)
            agent_tasks.append(tg.create_task(agent.run()))

        async def fabric_task():
            print(f"Input: {input}")
            output[0] = await fabric.run()
            print(f"Output: {output[0]}")
            for task in agent_tasks:
                task.cancel()

        tg.create_task(fabric_task())
    return output[0]


async def main():
    ds = load_dataset("MathArena/aime_2026")
    for example in ds["train"]:
        print(f"Solving problem {example['problem_idx']}")
        if example["problem_idx"] <= 8:
            continue
        problem = example["problem"]
        input = rf"""Solve the following math problem step by step. Put your answer inside \boxed{{}}.

{problem}

Remember to put your answer inside \boxed{{}}."""

        start = time.monotonic()
        output = await solve(input)
        latency = time.monotonic() - start
        print(f"Latency: {latency:.2f} seconds")

        try:
            output_answer = output.split("\\boxed{")[-1].split("}")[0]
            print(
                f"Predicted answer: {output_answer} | Ground truth answer: {example['answer']}"
            )
        except IndexError:
            print("Failed to extract answer from output.")
            output_answer = None

        with open("aime_results.jsonl", "a") as f:
            json.dump(
                {
                    "model": model,
                    "num_agents": 3 * num_faulty_agents + 1,
                    "problem_idx": example["problem_idx"],
                    # "problem": problem,
                    "predicted_answer": output_answer,
                    "ground_truth_answer": example["answer"],
                    "latency_seconds": latency,
                },
                f,
            )
            f.write("\n")

        print()


asyncio.run(main())
