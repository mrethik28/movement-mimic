export type TaskStep =
  | { action: "click"; target: string }
  | { action: "type"; target: string; text: string }
  | { action: "scroll"; target?: string };

export interface Task {
  id: string;
  steps: TaskStep[];
}

export const testTask: Task = {
  id: "basic-form-v1",
  steps: [
    { action: "click", target: "btn-action-a" },
    { action: "scroll", target: "input-name" },
    { action: "type", target: "input-name", text: "Ada Lovelace" },
    { action: "type", target: "input-email", text: "ada@example.com" },
    { action: "click", target: "btn-submit" },
  ],
};
