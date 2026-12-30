"""Group relative policy optimization on structured VNER examples."""

from utils.vision import NO_THINKING

from .data import training_dataset
from .rewards import extraction_reward
from .training import load_adapter


def trainer(args, processor, train, config):
    from trl import GRPOConfig, GRPOTrainer

    # TRL left-pads prompt IDs. The image token type IDs must use the same padding.
    processor.tokenizer.padding_side = "left"
    model = load_adapter(args)
    config = GRPOConfig(
        **config,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        beta=0.0,
        use_vllm=True,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=args.vllm_mem,
        chat_template_kwargs=NO_THINKING,
        log_completions=args.log_completions,
        num_completions_to_print=0,
    )

    def reward(completions, **kwargs):
        return extraction_reward(completions, supervise_blanks=args.supervise_blanks, **kwargs)

    return GRPOTrainer(
        model=model,
        args=config,
        processing_class=processor,
        train_dataset=training_dataset(train, args.max_pixels, grpo=True, seed=args.seed),
        reward_funcs=[reward],
    )
