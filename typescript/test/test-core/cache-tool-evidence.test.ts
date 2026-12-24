import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { evaluate } from "@/evaluate";
import {
  clearCache,
  flushCache,
  testCaseCacheKey,
} from "@/evaluate/test-run/cache";
import { ToolCorrectnessMetric, ToolUseMetric } from "@/metrics";
import { DeepEvalBaseLLM, type GenerationResult } from "@/models";
import {
  ConversationalTestCase,
  LLMTestCase,
  ToolCall,
  Turn,
} from "@/test-case";

// Only the tool evidence changes. The visible conversation stays identical.
class LocalJudge extends DeepEvalBaseLLM {
  calls = 0;
  getModelName() {
    return "local-judge";
  }
  async generate<T = string>(prompt: string): Promise<GenerationResult<T>> {
    this.calls++;
    const score = prompt.includes("restricted") ? 0 : 1;
    return { output: { score, reason: "local fixture" } as T, cost: 0 };
  }
}

const cwd = process.cwd();
const scratch = fs.mkdtempSync(path.join(os.tmpdir(), "tool-cache-"));
beforeAll(() => process.chdir(scratch));
afterAll(() => {
  process.chdir(cwd);
  fs.rmSync(scratch, { recursive: true, force: true });
});
afterEach(() => clearCache());

const lookup = (account: string) =>
  new ToolCall({ name: "lookup", inputParameters: { account } });
const catalog = (description: string) => [
  new ToolCall({ name: "lookup", description }),
];
const conversation = (account: string) =>
  new ConversationalTestCase({
    turns: [
      new Turn({ role: "user", content: "Look up my account" }),
      new Turn({
        role: "assistant",
        content: "Done",
        toolsCalled: [lookup(account)],
      }),
    ],
  });
const single = new LLMTestCase({
  input: "Look up my account",
  actualOutput: "Done",
  toolsCalled: [lookup("mine")],
  expectedTools: [lookup("mine")],
});
const config = {
  displayConfig: { printResults: false, showIndicator: false },
  cacheConfig: { useCache: true, writeCache: true },
};

test.each(["turn arguments", "conversation catalog", "single-turn catalog"])(
  "rechecks changed %s and retains both cached results",
  async (field) => {
    const model = new LocalJudge();
    const run = async (changed: boolean, useCache = true) => {
      const account =
        changed && field === "turn arguments" ? "restricted" : "mine";
      const availableTools = catalog(
        changed && field !== "turn arguments" ? "restricted" : "allowed",
      );
      const options = { model, availableTools, includeReason: false };
      const settings = useCache
        ? config
        : { ...config, cacheConfig: { useCache: false, writeCache: false } };
      const result =
        field === "single-turn catalog"
          ? await evaluate(
              [single],
              [new ToolCorrectnessMetric(options)],
              settings,
            )
          : await evaluate(
              [conversation(account)],
              [new ToolUseMetric(options)],
              settings,
            );
      flushCache();
      return result.testResults[0].metricsData?.[0];
    };
    expect(await run(true, false)).toMatchObject({ score: 0, success: false });
    expect(await run(false)).toMatchObject({ score: 1, success: true });
    expect(await run(true)).toMatchObject({ score: 0, success: false });
    const calls = model.calls;
    expect(await run(false)).toMatchObject({ score: 1, success: true });
    expect(await run(true)).toMatchObject({ score: 0, success: false });
    expect(model.calls).toBe(calls);
  },
);

test("turn keys preserve call order without storing raw arguments", () => {
  const tc = conversation("restricted");
  const calls = tc.turns[1].toolsCalled!;
  calls.push(lookup("mine"));
  const key = testCaseCacheKey(tc);
  expect(key).not.toContain("restricted");
  calls.reverse();
  expect(testCaseCacheKey(tc)).not.toBe(key);
});

test("enabling tool selection invalidates a deterministic pass", async () => {
  const model = new LocalJudge();
  const run = async (availableTools?: ToolCall[]) => {
    const metric = new ToolCorrectnessMetric({ model, availableTools });
    const result = await evaluate([single], [metric], config);
    flushCache();
    return result.testResults[0].metricsData?.[0]?.score;
  };
  expect(await run()).toBe(1);
  expect(await run(catalog("restricted"))).toBe(0);
  expect(await run([])).toBe(1);
  expect(model.calls).toBe(1);
});
