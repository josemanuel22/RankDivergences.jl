using Documenter, RankDivergences

makedocs(sitename="RankDivergences.jl", modules=[RankDivergences], checkdocs=:none,
    format=Documenter.HTML(prettyurls=get(ENV, "CI", "false") == "true"),
    pages=["Home" => "index.md"])

deploydocs(repo="github.com/josemanuel22/RankDivergences.jl.git", devbranch="main")
