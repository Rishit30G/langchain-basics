import { tool } from "@langchain/core/tools";
import { z } from "zod";
import { ChatGoogleGenerativeAI } from "@langchain/google-genai";
import { MessagesAnnotation, StateGraph } from "@langchain/langgraph";
import { ToolNode } from "@langchain/langgraph/prebuilt";
import { config } from 'dotenv';

config();

const llm = new ChatGoogleGenerativeAI({
    apiKey: process.env.GOOGLE_API_KEY,
    model: "gemini-2.5-flash",
});

const subtract = tool(async({a, b}) => {
    return a - b; 
}, {
    name: 'subtract',
    description: 'Subtracts two numbers',
    schema: z.object({
        a: z.number("The first number"),
        b: z.number("The second number")
    })
})


const multiply = tool(async({a, b}) => {
    return a * b;
}, {
    name: 'multiply', 
    description: 'multiplies two numbers together', 
    schema: z.object({
        a: z.number("The first number"), 
        b: z.number("The second number")
    })
});

const add = tool(
  async ({ a, b }) => {
    return a + b;
  },
  {
    name: "add",
    description: "Add two numbers together",
    schema: z.object({
      a: z.number().describe("first number"),
      b: z.number().describe("second number"),
    }),
  }
);

const divide = tool(
  async ({ a, b }) => {
    return a / b;
  },
  {
    name: "divide",
    description: "Divide two numbers",
    schema: z.object({
      a: z.number().describe("first number"),
      b: z.number().describe("second number"),
    }),
  }
);

const tools = [add, multiply, divide]; 
const llmWithTools = llm.bindTools(tools);


//Nodes 
async function llmCall(state){
    const result = await llmWithTools.invoke([
        {
            role: "system", 
            content: "You are a helpful assistant tasked with performing arithmetic on a set of inputs, having some general knowledge about the world and performing counting operations."
        },
        ...state.messages
    ]); 

    return {
        messages: [result]
    }
};


const toolNode = new ToolNode(tools); 


function shouldContinue(state){
    const messages = state.messages; 
    const lastMessage = messages.at(-1); 

    if(lastMessage?.tool_calls?.length){
        return "Action";
    }

    return "__end__";
}

const agentBuilder = new StateGraph(MessagesAnnotation).addNode("llmCall", llmCall).addNode("tools", toolNode).addEdge("__start__", "llmCall").addConditionalEdges("llmCall", shouldContinue, {"Action": "tools", "__end__": "__end__"}).addEdge("tools", "llmCall").compile();

const messages = [{
    role: "user",
    content: "What is the capital of France?. Count the number of letters in that and then subtract it by 2."
}]; 

const result = await agentBuilder.invoke({ messages }); 
console.log(result.messages);