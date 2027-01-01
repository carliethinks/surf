# Surfs Up Game Character Creator

  [Surfs Up Character Model Official Website](https://surfsup.website/workshop/characters)  
 
  
  [Surfs Up Character Github](https://github.com/SurfsUpGame/SurfsUpCharacters) bearlikelion based



# Noted from Surfs Up 
When something looks wrong:

| Problem | Solution |
|---|---|
| The arms look bent in the game | The model was not in a T-pose. Press **T-Pose Arms**, then export again. |
| A part stretches when the character moves | It follows the wrong bone. Select the part, switch to **Weight Paint** mode, and paint it onto the correct bone. For a hat or sword, one bone at full weight is enough. |
| A part is missing | Check lists every object that is not skinned to the armature. Place the markers again with all parts selected, or attach it to a bone with **`Ctrl+P` → Bone**. |
| The model is plain white | Its color comes from shader nodes that a GLB cannot hold. Bake the color to an image and plug that into **Base Color**. |
| The markers start in the wrong place | The first guess is based on human proportions. Drag them into place on models with big heads or short legs. |

### Export Limits Surfs UP

| File | One GLB, up to 20 MB |
|---|---|
| Triangles | 60,000 |
| Materials | 8 |
| Textures | 24, saved at 1024 pixels or less |
| Height | 0.3 to 3.2 m, including hats and wings; hips no higher than 1.3 m |
| Reach | 1.5 m from the center in every direction |



bearlikelion Copyright 2026   
Contribute to [bearlikelions'](https://github.com/bearlikelion)  development by creating an account on GitHub.


Happy with results, I created two models and uploaded them into the game an workshop among with other players. 


___
# Carlie's Character Model testbed

| Software               | Website and Write Up                                                                                                                                                                                                            |
| ---------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Git                    | used by the BMAD installer, Skills CLI, and build workflows  GIT Version Control System                                                                                                                                         |
| Node.Js with ==NPM==   | used by the installer, Skills CLI, and build workflows  [Node.Js](https://nodejs.org/en)      ==[An Introduction to NPM Package Manager](https://nodejs.org/learn/getting-started/an-introduction-to-the-npm-package-manager)== |
| Python                 | [Documentation](https://docs.python.org/3.15/index.html)<br>[Online Tutorial](https://docs.python.org/3.15/tutorial/index.html)                                                                                                 |
| UV                     | project setup and BMad’s bundled Python helper scripts   [Introduction](https://docs.astral.sh/uv/)                                                                                                                             |
| AI Tool                | Claude Code, Codex, or Cursor I used [AntiGravity](https://antigravity.google/) this time                                                                                                                                       |
| AI Method and Plug Ins | [BMad](https://github.com/bmad-code-org/BMAD-METHOD) 🌟 100% free. 100% open source. Always. No paywalls. No gated content. Knowledge shared, not sold.                                                                         |
| Blender                | [Blender 4.2 or newer](https://www.blender.org/download/) 
| Blender `surfsup.characters` Add On | [Website and Download](https://surfsup.website/workshop/characters)


![Vulcan Git Bash Blender Python Workspace](https://github.com/carliethinks/misc/blob/main/showcase/VulcanGitbashBlenderPy%20Workspace.png)  
![Carlie's Mrs. Frizzle Surfs Up Texture Details](https://github.com/carliethinks/misc/blob/main/showcase/CarliesMrsFrizzleSurfsUpTextureDetails.png)
![Vulcan Git Bash Blender Python Scripting Process](https://github.com/carliethinks/misc/blob/main/showcase/VulcanGitbashBlenderPyScriptingProcess.png)
![Vulcan Blender Surfs Up Character Plugin](https://github.com/carliethinks/misc/blob/main/showcase/VulcanBlenderSurfsUpCharacterPlugIn.png)
![Git BMAD Plugin](https://github.com/carliethinks/misc/blob/main/showcase/Gitbmadplugin.png)  
![PowerShell AntiGravity Install](https://github.com/carliethinks/misc/blob/main/showcase/PowershellAntiGravityInstall.png)
![Git BMAD Setup](https://github.com/carliethinks/misc/blob/main/showcase/Gitbmadsetup.png)
