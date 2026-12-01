# Instructions for MLX

## Agent rules

This is the swissarmyhammer fork of ml-explore/mlx. `stable` is our branch;
`main` mirrors upstream.

- Agents commit and push their work on fork branches, with their own commit
  messages
- Do NOT open PRs, issues, or comments on ml-explore/mlx; upstream forbids
  AI-generated submissions, so the user files those

## Code standards

- Keep code comments concise (usually 1-2 lines)
- Avoid redundant or excessive inline commentary
- Use ASD-STE100 Simplified Technical English, simple wordings

### Examples

```c++
  // Good (no comment)

  std::string module_name =
    fmt::format("{}_{:x}", name_, std::hash<std::string>{}(source_));

  // Bad (excessive comment for explicit code)

  // The module cache is keyed on this name, so it has to include the source:
  // two kernels sharing a name but not a body would otherwise both run
  // whichever was compiled first. Same fix as 3833 on the Metal side.
```
