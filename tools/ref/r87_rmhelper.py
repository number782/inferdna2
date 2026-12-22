p=r'crates/inferdna2-cli/src/main.rs'
s=open(p,encoding='utf-8').read()
a=s.index('#[allow(clippy::too_many_arguments)]\nfn run_qwen4_cpu(')
b=s.index('fn cmd_chat(')
s=s[:a]+s[b:]
s=s.replace('    expand_image_placeholders, KvFormat, MoeStats, MuseVision, Qwen4Cpu, SamplingParams,\n    VisionEmbeddings,\n','    expand_image_placeholders, KvFormat, MoeStats, MuseVision, SamplingParams, VisionEmbeddings,\n',1)
s=s.replace('use inferdna2_model::ModelConfig;\n','',1)
open(p,'w',encoding='utf-8',newline='').write(s)
print('helper removed')
