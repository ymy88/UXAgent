import asyncio
import inspect
import json
import logging
import time
from typing import Optional, Union

from . import context, gpt
from .gpt import async_chat, load_prompt
from .memory import Action, Memory, MemoryPiece, Observation, Plan, Reflection, Thought

PERCEIVE_PROMPT = load_prompt("perceive")
REFLECT_PROMPT = load_prompt("reflect")
WONDER_PROMPT = load_prompt("wonder")
PLANNING_PROMPT = load_prompt("planning")
ACTION_PROMPT = load_prompt("action")
FEEDBACK_PROMPT = load_prompt("feedback")
logger = logging.getLogger(__name__)


# context manager to log api calls
class LogApiCall:
    def __enter__(self):
        Agent.api_call_count += 1
        logger.info("API call count: %s", Agent.api_call_count)
        self.method_name = inspect.currentframe().f_back.f_code.co_name
        self.retrieve_result = []
        self.request = []
        self.response = []
        self.start_time = time.time()
        context.api_call_manager.set(self)

    def __exit__(self, exc_type, exc_value, traceback):
        context.api_call_manager.set(None)
        with open(
            context.run_path.get()
            / "api_trace"
            / f"api_trace_{Agent.api_call_count}.json",
            "w",
        ) as f:
            json.dump(
                {
                    "request": self.request,
                    "response": self.response,
                    "method_name": self.method_name,
                    "retrieve_result": self.retrieve_result,
                    "time": time.time() - self.start_time,
                },
                f,
            )
        logger.info(f"API Call time: {time.time() - self.start_time}")


class Agent:
    memory: Memory
    persona: str
    current_plan: Optional[Plan]
    last_reflect_index = 0
    api_call_count = 0
    observation: Optional[Observation] = None
    deny_list = ["Crime", "crime", "Security", "security"]

    def __init__(self, persona, intent):
        self.memory = Memory(self)
        self.persona = persona
        self.intent = intent
        self.current_plan = None

    async def perceive(self, environment):
        environment_full = json.dumps(environment)

        for denied_word in self.deny_list:
            environment_full = environment_full.replace(denied_word, "***")
        # print(environment_full)
        logger.info("agent perceiving environment...")
        with LogApiCall():
            request = [
                {"role": "system", "content": PERCEIVE_PROMPT},
                {"role": "user", "content": environment_full},
            ]
            result = await async_chat(request, json_mode=True, max_tokens=8192)
            result = json.loads(result)
            print(result)
            self.observation = result["observations"][0]
            await self.memory.add_memory_piece(
                Observation(result["observations"][0], self.memory, environment)
            )

    @staticmethod
    def format_memories(memories: list[MemoryPiece], sort_by_kind=True) -> list[str]:
        # sort by kind and timestamp
        if sort_by_kind:
            memories = sorted(memories, key=lambda x: (x.kind, x.timestamp))
        importances_str = [
            f"{m.importance:.2f}" if m.importance != -1 else "N/A" for m in memories
        ]
        memories_str = [
            f"""timestamp: {m.timestamp}; kind: {m.kind}; importance: {i}, content: {m.content}"""
            for m, i in zip(memories, importances_str)
        ]
        return memories_str

    async def feedback(self, obs):
        last_action = None
        last_plan = self.current_plan
        # todo: allow many actions in a timestamp.
        for m in self.memory.memories[::-1]:
            if isinstance(m, Action):
                last_action = m
                break
        assert last_action is not None
        assert last_plan is not None
        with LogApiCall():
            resp = await async_chat(
                [
                    {"role": "system", "content": FEEDBACK_PROMPT},
                    {
                        "role": "user",
                        "content": json.dumps(
                            {
                                "persona": self.persona,
                                "last_action": last_action.raw_action,
                                "last_plan": last_plan.content,
                                "observation": obs,
                            }
                        ),
                    },
                ],
                json_mode=True,
            )
        resp = json.loads(resp)
        logger.info("feedback: %s", resp)
        for thought in resp["thoughts"]:
            await self.memory.add_memory_piece(Thought(thought, self.memory))

    async def reflect(self, is_ending=False):
        # we reflect on the most recent memories
        # two most recent memories (last observasion, reflect, plan, action)
        logger.info("reflecting on memories ...")
        # memories = [
        #     i for i in self.memory.memories if i.timestamp >= self.memory.timestamp - 1
        # ]
        memories = self.memory.memories[self.last_reflect_index :]
        self.last_reflect_index = len(self.memory.memories)
        memories = self.format_memories(memories)
        model_input = {
            "current_timestamp": self.memory.timestamp,
            "memories": memories,
            "persona": self.persona,
        }
        if is_ending:
            model_input["note"] = "The session is ending. Produce your final reflection and then stop."
        # with LogApiCall():
        reflections = await async_chat(
            [
                {"role": "system", "content": REFLECT_PROMPT},
                {"role": "user", "content": json.dumps(model_input)},
            ],
            log=False,
            json_mode=True,
            model="small",
        )
        reflections = json.loads(reflections)["insights"]
        logger.info("reflections: %s", reflections)
        for r in reflections:
            await self.memory.add_memory_piece(Reflection(r, self.memory))
        # todo

        # logger.info(
        #     f"reflecting on {questions}",
        # )
        # reflections = []
        # answers = []
        # requests = [
        #     [
        #         {
        #             "role": "system",
        #             "content": REFLECT_ANSWER_PROMPT,
        #         },
        #         {
        #             "role": "user",
        #             "content": json.dumps(
        #                 {
        #                     "question": q,
        #                     "memories": self.format_memories(
        #                         await self.memory.retrieve(q)
        #                     ),
        #                 }
        #             ),
        #         },
        #     ]
        #     for q in questions
        # ]
        # results = await asyncio.gather(
        #     *[
        #         async_chat(
        #             r,
        #             response_format={"type": "json_object"},
        #         )
        #         for r in requests
        #     ]
        # )
        # for answer in results:
        #     answer = json.loads(answer)
        #     if answer["answer"] != "N/A":
        #         answers.append(answer)
        # try:
        #     for answer in answers:
        #         reflections.append(
        #             Reflection(
        #                 answer["answer"],
        #                 self.memory,
        #                 [memories[i] for i in answer["target"]],
        #             )
        #         )
        # except IndexError as e:
        #     logger.error("Reflection failed: %s", e)
        #     await self.memory.add_memory_piece(
        #         Thought("Reflection failed", self.memory)
        #     )

    async def wonder(self, is_ending=False):
        logger.info("wondering ...")
        memories = self.memory.memories[-50:]  # get the last 50 memories
        memories = self.format_memories(memories)
        model_input = {
            "persona": self.persona,
            "memories": memories,
            "intent": self.intent,
        }
        if is_ending:
            model_input["note"] = "The session is ending. Produce your final thought and then stop."
        # with LogApiCall():
        resp = await async_chat(
            [
                {"role": "system", "content": WONDER_PROMPT},
                {
                    "role": "user",
                    "content": json.dumps(model_input),
                },
            ],
            log=False,
            json_mode=True,
            model="small",
        )
        resp = json.loads(resp)
        logger.info("wondering: %s", resp)
        for thought in resp["thoughts"]:
            await self.memory.add_memory_piece(Thought(thought, self.memory))

    async def plan(self, env):
        logger.info("planning ...")
        with LogApiCall():
            memories = await self.memory.retrieve(
                self.intent,
                include_recent_observation=True,
                include_recent_action=True,
                include_recent_plan=True,
                include_recent_thought=True,
                trigger_update=False,
                kind_weight={"action": 10, "plan": 10, "thought": 10, "reflection": 10},
            )
            memories = self.format_memories(memories)
            new_plan = ""
            rationale = ""
            while True:
                resp = await async_chat(
                    [
                        {
                            "role": "system",
                            "content": PLANNING_PROMPT,
                        },
                        {
                            "role": "user",
                            "content": json.dumps(
                                {
                                    "persona": self.persona,
                                    "intent": self.intent,
                                    "memories": memories,
                                    "current_timestamp": self.memory.timestamp,
                                    "old_plan": "N/A"
                                    if self.current_plan is None
                                    else self.current_plan.content,
                                    "tabs": env.get("tabs", []),
                                }
                            ),
                        },
                    ],
                    json_mode=True,
                    # enable_thinking=True,
                    model="small",
                )
                # # print(resp)
                resp = resp
                resp = json.loads(resp)
                if "plan" in resp and "rationale" in resp and "next_step" in resp:
                    # logger.info(
                    #     "retrieved memory for planning: %s", "\n".join(memories)
                    # )
                    new_plan = resp["plan"]
                    rationale = resp["rationale"] if "rationale" in resp else "N/A"
                    next_step = resp["next_step"]
                    # make sure they are str
                    if isinstance(new_plan, str) and isinstance(rationale, str):
                        break
                logger.info("invalid response, rethinking... ")
                logger.info("response: %s", resp)
        logger.info("plan: %s", new_plan)
        logger.info("rationale: %s", rationale)
        logger.info("next_step: %s", next_step)
        self.current_plan = Plan(new_plan, self.memory, next_step)
        await self.memory.add_memory_piece(Thought(rationale, self.memory))
        await self.memory.add_memory_piece(self.current_plan)

    @staticmethod
    def _truncate_html(html: str, max_chars: int) -> str:
        if len(html) <= max_chars:
            return html
        # Keep the start of the page; most actionable elements are near the top.
        return html[:max_chars] + "\n... [page HTML truncated] ..."

    async def act(self, env):
        memories = await self.memory.retrieve(
            self.current_plan.next_step,
            trigger_update=False,
            kind_weight={"observation": 0, "action": 10, "thought": 10},
        )
        memories = self.format_memories(memories)
        assert self.current_plan is not None
        clickables = [e for e in env["clickable_elements"] if e is not None]
        inputs = [e for e in env["clickable_elements"] if e is not None]
        selects = [e for e in env["clickable_elements"] if e is not None]

        full_html = env["html"]
        # Retry with progressively shorter HTML if the response is truncated.
        max_html_lengths = [15000, 8000, 4000]
        last_error = None
        for max_len in max_html_lengths:
            truncated_html = self._truncate_html(full_html, max_len)
            with LogApiCall():
                action_text = await async_chat(
                    [
                        {"role": "system", "content": ACTION_PROMPT},
                        {
                            "role": "user",
                            "content": json.dumps(
                                {
                                    "valid_targets": {
                                        "inputs": inputs,
                                        "clickable": clickables,
                                        "selects": selects,
                                    },
                                    "persona": self.persona,
                                    "intent": self.intent,
                                    "plan": self.current_plan.content,
                                    "next_step": self.current_plan.next_step,
                                    "environment": truncated_html,
                                    "tabs": env.get("tabs", []),
                                    "recent_memories": memories,
                                }
                            ),
                        },
                    ],
                    json_mode=True,
                )
            try:
                actions = json.loads(action_text)
                break
            except json.JSONDecodeError as e:
                last_error = e
                logger.warning(
                    "Action JSON parse failed with HTML length %d (%s); retrying with shorter HTML.",
                    max_len,
                    e,
                )
                continue
        else:
            raise Exception(
                f"Failed to parse action JSON after truncating HTML to lengths {max_html_lengths}."
            ) from last_error

        logger.info("actions: %s", actions)

        # Guard: typing into an input should be preceded by a click on the same input.
        # If the model returns a type action and the last action was not a click on
        # the same target, replace it with a click first. The next planning cycle will
        # then observe the focused input and emit the type action.
        if actions["actions"]:
            first_action = actions["actions"][0]
            if first_action.get("action") == "type":
                target = first_action.get("target")
                last_click_target = None
                for m in self.memory.memories[::-1]:
                    if isinstance(m, Action):
                        try:
                            raw = json.loads(m.raw_action)
                            if raw.get("action") == "click":
                                last_click_target = raw.get("target")
                                break
                        except Exception:
                            pass
                if last_click_target != target:
                    click_action = {
                        "action": "click",
                        "target": target,
                        "description": f"Clicking {target} input field to focus it before typing",
                    }
                    logger.info(
                        "Guard: replacing type with click on %s (last click was on %s)",
                        target,
                        last_click_target,
                    )
                    actions["actions"] = [click_action]

        for action in actions["actions"]:
            await self.memory.add_memory_piece(
                Action(action["description"], self.memory, json.dumps(action))
            )

        return actions["actions"][0]

    async def add_thought(self, thought):
        await self.memory.add_memory_piece(Thought(thought, self.memory))
        await self.memory.add_memory_piece(Thought(thought, self.memory))
        await self.memory.add_memory_piece(Thought(thought, self.memory))
        await self.memory.add_memory_piece(Thought(thought, self.memory))
        await self.memory.add_memory_piece(Thought(thought, self.memory))
        await self.memory.add_memory_piece(Thought(thought, self.memory))
