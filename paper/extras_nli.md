## Sampling noise, NLI, T=0.7, 3 seeds (flip %)

|model|within UR|within RM|UR vs RM|
|-|-|-|-|
|Llama-3-2-3B-Instruct__16bit|15.6|32.0|34.9|
|Meta-Llama-3-1-8B-Instruct__4bit|17.3|27.1|42.2|
|Qwen2-5-3B-Instruct__16bit|5.3|5.8|16.2|
|Qwen2-5-3B-Instruct__4bit|4.9|4.0|31.3|
|Qwen2-5-7B-Instruct__4bit|1.3|0.9|7.1|

## English vs native instructions, NLI, greedy

|model|UR en-instr|UR native|RM en-instr|RM native|flip en-instr|flip native|
|-|-|-|-|-|-|-|
|Llama-3-2-3B-Instruct__16bit|36.4|27.2|39.5|5.3|12.9|30.1|
|Meta-Llama-3-1-8B-Instruct__4bit|not finished||||||
|Qwen2-5-3B-Instruct__16bit|50.0|46.5|43.7|41.6|16.1|50.9|
|Qwen2-5-3B-Instruct__4bit|56.1|45.8|49.4|41.7|29.5|32.7|
|Qwen2-5-7B-Instruct__4bit|39.3|44.2|36.5|43.8|5.2|19.8|
